# Large images

IMPACT-Reg registers a pair of any size with nothing to set: whole where it fits the device, at native resolution by
boxes where it does not. The outputs are on the native fixed grid. The same command
works for a brain MRI and for a light-sheet volume of a billion pixels:

```bash
impact-reg-konfai register FireANTs#syn -f fixed.ome.zarr -m moving.ome.zarr -o Output --gpu 0
```

## How a run is sized

Each preset declares what one pixel of the pair costs it at its peak, on the GPU and in RAM
(`vram_bytes_per_voxel` and `ram_bytes_per_voxel` in its `app.json`, which `show NAME` prints). Before a preset runs,
KonfAI turns that cost into the number of pixels it can register in one piece:

- **on a GPU**, from the memory free on the card when the run starts, keeping a 20 % margin, and from the RAM as on
  the CPU below, whichever holds fewer pixels;
- **on the CPU**, from the RAM available to the run (the machine's, or its cgroup or SLURM limit), keeping a 20 %
  margin.

Every published preset declares its cost, so every run is sized. A preset that declares none gets the pair whole.

## Routes

`--out-of-core` chooses how a pair registers:

| Route | What it does |
|---|---|
| `auto` (default) | whole where the pair fits the device, sampled where it does not; a preset of another engine than elastix, ConvexAdam and FireANTs whole on a pair KonfAI resamples to fit |
| `whole` | the preset in one piece on the native pair, whatever the plan; refused if KonfAI had to resample it to fit |
| `tiled` | two passes (below), for the presets that have a tile pass |
| `sampled` | at native resolution, by boxes (below), even a pair that fits |

## Two passes (`--out-of-core tiled`)

  1. **Global pass.** The whole preset (rigid, affine, deformable) runs once on the pair, resampled by KonfAI onto a
     grid just coarse enough to fit. Its field comes back onto the native fixed grid.
  2. **Tile pass.** The moving image is warped through that first result, then the same `Prediction.yml`, without the
     stages that move the pair whole, refines it on native tiles with a 20 % overlap, blended where they meet. A tile
     the fixed mask does not reach gets a zero field without running. The two fields are composed on the native grid.

Only presets with a stage worth refining locally have a tile pass: `Elastix#rigid_bspline`,
`ConvexAdam#composite`, `ConvexAdam#impact_cbct` and the FireANTs presets. The others have none, and refuse `tiled`:
`Elastix#rigid`, `ConvexAdam#coarse`, `Elastix#impact_static`, whose features are computed at a few millimeters
anyway, and `ConvexAdam#impact_mrct`, whose organ-level features need the whole image around them.

The plan is printed before the run:

```text
[ImpactReg] FireANTs#syn: 257 x 665 x 887 voxels, more than the 19,636,779 it registers whole on this GPU: the preset
on the whole pair resampled to fit, then its deformable stage on native tiles of at most 17,705,407 voxels.
```

If a pass still runs out of GPU memory, because another process took some of it, KonfAI shrinks the pass and runs it
again. There is no such second chance on the CPU: Linux kills a process that runs out of RAM, which is why a CPU run
is sized from the RAM before it starts.

## Sampled, at native resolution

The sampled route registers a pair at native resolution in one pass,
never resampled, never held whole. The image never changes; what an iteration looks at is the engine's: every box
of the pair, or with `--samples` a random subset drawn anew at each one (elastix draws its own points either way). The
inputs are first read once, by bands, and
written as uncompressed twins the engines map or read by boxes, measured in the fixed image's finest pixel as a run on
the whole pair is (a preset's lengths are pixels); the fields and transforms come back in millimeters. A mask lying
on another grid than its image goes onto it first, streamed. The strategy registers a plane as it registers a
volume, on its own grid, once. With `--host` it runs on the konfai-apps server (the runner `impact_reg_sampled`, which
the server's IMPACT-Reg installs): the images go up in a stream, the fields and compact transforms come back, and the
moved images are derived here. `--tta` runs the copies the app allows (`app.json`'s `tta`, none for the shipped
presets), as on the other routes. `--seed` seeds its draws, as it seeds the engine's on every route, and
`--output-format` is the form its field is written in.

### ConvexAdam

1. **Twins.** Each input is read once, by bands, and written as an HDF5 image in ITK's layout with 32-pixel chunks
   (`impact_reg_konfai.native`): the stages read boxes with their halo from it, which touch the few chunks under
   them wherever they land. A mask lying on another grid than its image goes onto it first, streamed.
2. **Coarse stage by regions.** When the preset has one (itk-impact's `ImpactCoarseRegistration`), one pass over
   the boxes pools the native MIND features to its coarse grid, which stays on the device; its cost volume is then
   built by boxes of that grid, never whole, and the coupled-convex iterations run on the pooled maps. Its field
   starts the fine stage.
3. **Fine stage by regions.** One pass reads the pair by boxes of `--region-size` pixels through streaming readers
   and pools the native MIND features to the control grid of the preset's fine stage (itk-impact's
   `ImpactFineRegistration`): the pair is read once. Where the pooled maps fit the device's budget, the preset's
   `iterations` run on them whole, ConvexAdam's own Static mode. Where they do not, the maps, the control grid
   and the optimizer's state live in files of `--tmp-dir` and every iteration steps every cell, by bricks the
   device holds: the same iterations, at any size. With `--samples N`, the similarity of every iteration reads N
   points drawn anew at each one (cells of the control grid in Static mode, pixels of the fixed image in Jacobian
   mode), as elastix's metric reads its points, and every cell still steps; the iterations stay the preset's. Give `--tmp-dir` a directory on a disk for a pair larger than memory.
   The dense field is written by regions; the field on the control grid is written beside it,
   `<preset>_ControlGrid.mha`. A preset with the coarse stage alone (`ConvexAdam#coarse`, `#impact_mrct`) writes
   that stage's field, interpolated from its grid region by region.

### elastix

elastix draws the samples of its metric at every iteration: it is a sampled registration already. What keeps a
large pair out of its reach is that it holds every image whole, with a copy for each pyramid level and each
interpolator. With `-out-of-core`, elastix maps the pixels of the pair from the files themselves and the system pages
them in as the samples of an iteration read them. It keeps no copy of a full-size image: the finest pyramid level is
the image, and an interpolation of order 1 reads it directly. The preset runs as it is, and the transform is the one
of a run in memory, bit for bit, given the same images and the preset's own samples (no `--samples`), at every
interpolation order. At order 3 the coefficients are kept in double precision, twice the image's bytes to page; single
precision halves them and runs out of core 1.3 to 1.8 times faster, no longer bit for bit at order 3, whole and
sampled alike:

    --set "parameter_overrides=['Interpolator=\"BSplineInterpolatorFloat\"']"

It needs an elastix-IMPACT build that has `-out-of-core` (`KONFAI_ELASTIX_DIR`). The
dense field is the transform sampled on the fixed grid band by band; the transform itself is written beside it as
`<preset>_Transform.h5`.

### FireANTs

FireANTs holds both images, the warp and its Adam moments on the device and steps every pixel at every iteration. Here
the same iteration runs on boxes, as large as the device holds; with `--samples`, the metric of an iteration reads that
many pixels, drawn anew at each one, as elastix draws its points: greedy and the B-spline draw them in the fixed mask,
when masked, and SyN over the level, its warp moving the fixed mask too, the masked metric then weighing them. A level
whose pixels (or whose mask's, when drawn in it) `--samples` covers is scored whole, as without it, and leaves its scale
once its loss stops falling, as FireANTs does. The pyramid levels are files of the workspace; the warps and their Adam
moments stay on the GPU when they fit three quarters of its free memory, else in host memory while the memory budget
holds them, and in files beyond, where every step writes them back to the disk.

1. **Rigid and affine.** Without `--samples`, an iteration scores every box of the level, FireANTs' own iteration.
   With it, the fixed level is read at the pixels drawn and the moving one where the transform sends them: a noisy
   estimate of the whole level's gradient. The step then falls as elastix's gain does, `a / (A + k + 1)^0.602` with
   `A = 50`, and a scale ends on the mean of the transforms of its second half, where the noise of the draws
   averages out as the iterations grow. A scale runs the preset's iterations.
2. **Greedy or SyN.** An iteration steps every box: their smoothed gradients folded into Adam's moments (a box's
   gradient is the whole grid's over its pixels), then their steps, normalized by the largest direction, composed
   and smoothed, which is FireANTs' iteration on the whole pair. With `--samples`, the metric is read at the pixels
   drawn and every pixel still steps, over the preset's iterations.
   With `deformable_method=bspline`, each box adds its gradient to the control points under it, which stay on the GPU
   and step once an iteration.
3. **IMPACT.** With `--samples`, the loss reads that share of the pixels itself (its `voxel_sampling`). Jacobian
   mode runs the networks on each box, or on the patch of their receptive field around each pixel drawn. Static
   mode first predicts the feature volumes as a
   segmentation is predicted, block by block into files: each layer assembled on its own grid, its PCA fitted there,
   then brought onto the image's as a run on the whole pair brings it. Then it registers them.
4. **Field.** Written block by block; for SyN the forward warp is read through the inverse of the reverse one,
   computed on each block.

A level the samples hold whole is registered as FireANTs registers it: each stage is then FireANTs' on the whole
image. `feature_map_update_interval` is not
available by boxes.

When a feature network compares the images, the twins are written with their pixel axes along LPS, permuted and flipped
as a run on the whole pair reorients its images (nothing resampled; an oblique image keeps the rotation left), since a
network computes its channels along the pixel axes. On grey values, and for ConvexAdam on MIND alone, they keep the axes
of the images. The field comes back on the fixed image's own grid.

## Options

| Option | Effect |
|---|---|
| `--tmp-dir DIR` | where the intermediates go (default: a hidden directory beside `--output`) |
| `--fields-only` | write the transform only, skip the moved image |
| `--out-of-core ROUTE` | `auto`, `whole`, `tiled` or `sampled` (see *Routes*) |
| `--region-size N` | side of a box of the sampled mode, in pixels (default 64; ConvexAdam, FireANTs). Without `--samples`, FireANTs' deformable stage takes larger ones when the GPU has room: the result does not depend on them |
| `--samples N` | points the similarity reads at every iteration, drawn anew at each one, over the preset's iterations, as elastix's metric does: elastix's points, ConvexAdam's control-grid cells (pixels in Jacobian mode), FireANTs' pixels |

A tiled run is sized from the memory free when it starts, so a busy GPU can change its plan, and with it the result,
slightly; so can it the blocks a sampled FireANTs run extracts its Static features by, at their faces. `register.json` records the plan every preset started with (`plans`) and, per rank, the final plan it ran on after
any out-of-memory re-plan (`ran`); the cases a rank finished before a restart ran on the plan before.

## Disk and RAM

**Disk.** The intermediates are volume-sized: 24 bytes per fixed pixel for each preset's field, plus their mean when
ensembling, and about 60 bytes per pixel at the peak of a two-pass run. The output transform alone is 24 bytes per
pixel, 29 GB for the 1.2 billion pixels of a 40 µm mouse brain. `register` checks the free disk before it starts.

**RAM.** Resampling, warping, composing and averaging are streamed: they read and write regions, never the whole
volume. Outputs are streamed too, in every format except DICOM: `.mha`, `.nii`, `.nii.gz`, `.nrrd` and OME-Zarr. A
DICOM output is written whole, since its rescale slope and intercept depend on the whole volume, and so are the
all-ones masks a DICOM pair gets when you leave its masks out: within the memory budget only, past it the run is
refused, so give the masks yourself or convert the pair. A moved OME-Zarr store comes with a pyramid, halved down to
about 256 pixels along its longest axis.

**3D Slicer.** SlicerImpactReg holds what it shows in memory: the moved image, and for uncertainty every preset's field
as a dense vector volume. A pair the CLI registers out of core may not fit there; run it from the CLI and load a
coarser level (an OME-Zarr pyramid) to look at it.
