# How IMPACT-Reg works

## The pipeline

```text
impact-reg-konfai register PRESET -f fixed -m moving
        │
        ▼
preset (a KonfAI app on Hugging Face VBoussot/ImpactReg: app.json, Prediction.yml, engine parameters)
        │   resolved and cached by konfai-apps; its requirements pip-installed on first use
        ▼
konfai-apps infer            one subprocess per preset: reads the pair, runs the engine, writes the field
        │
        ├── elastix-IMPACT   elastix binary with the IMPACT metric (B-spline, ASGD)
        ├── FireANTs         rigid → affine → SyN on the GPU, optionally on IMPACT features
        └── ConvexAdam       itk-impact: coarse discrete search, then Adam refinement
        │
        ▼
the transform: a displacement field on the fixed grid (several presets: averaged voxel by voxel),
               or the form a single preset found (an affine, elastix's rigid then B-spline)
        │
        ▼
Moved image · eval (MAE, Dice, TRE, Jacobian) · uncertainty (spread of an ensemble) · apply (more images)
```

A pair larger than a preset registers whole is split: the preset runs once on a coarse copy of the whole pair, then
its deformable stage refines the result on native-resolution tiles (see [Large images](large-images.md)).

### 2-D images

A 2-D image registers as a volume does: `register`, `eval` and `uncertainty` take a single-channel image of any form,
`apply` one of any number of channels, and `register` gives back a 2-D moved image in that form and a 2-D transform in
the form of the preset's output dataset, `Transform.h5` or `Transform.ome.zarr`. The presets' configurations and
KonfAI's patches are 3-D, so the pair goes through them one plane thick, and the engine registers the plane itself:
elastix and FireANTs in 2-D, ConvexAdam on the 2-D version of its MIND model. The IMPACT presets on elastix and
FireANTs, and the presets on a model with no 2-D version (TotalSegmentator), are refused.

## The transform and its conventions

`Output/<case>/Transform.h5` is an ITK `DisplacementFieldTransform` stored as HDF5, readable by SimpleITK, ITK, 3D Slicer
and ANTs. A linear preset (`Elastix#rigid`) writes the one `AffineTransform` its
stages found instead, and as an OME-Zarr output (`Transform:omezarr`) an RFC-5 `affine` transformation on its own,
twelve numbers where the same registration as a field weighs megabytes. Both forms map fixed points to moving points:

| Property | Value |
|---|---|
| Grid | the fixed image's: same size, origin, spacing and direction |
| Direction | maps a point of the **fixed** image to the matching point of the **moving** image (ITK's pull-back convention) |
| Moved image | `moved(x) = moving(x + D(x))` for every fixed pixel `x`: resampling the moving image through the transform |
| Vector components | physical x, y, z (LPS, as ITK), not pixel axes; the direction matrix is already applied |
| Units | millimeters: NIfTI, MHA, NRRD and DICOM are read as such, and an OME-Zarr store in another unit (micrometers) is converted on read |
| Outside the grid | zero displacement |
| Size on disk | 24 bytes per fixed pixel (float64), whatever the preset: 175 MB for 240 × 180 × 176 |

`Transform:omezarr` in the preset's output dataset writes the same field as `Output/<case>/Transform.ome.zarr`, an NGFF
RFC-5 displacement field: float32, its components in the axes' order (dz, dy, dx) and in the images' unit. A reader
such as ngff-zarr applies it as the field a `displacements` transformation names, and `NgffScene` puts it with the two
images in one OME-Zarr 0.6 store, as it is. RFC-5 places a field by a scale and a translation: on an oblique grid, the
rotation is the store's grid transformation, which only KonfAI applies to a field.

Consequences worth knowing:

- **Landmarks** go the same way as the transform: a fixed landmark `p` lands on `p + D(p)`, which should be its moving
  partner. `eval` measures TRE exactly like that.
- **Segmentations of the moving image** follow the moved image: `impact-reg-konfai apply --labels` warps them with
  nearest-neighbor interpolation. There is no inverse transform: to bring fixed-side data onto the moving image,
  register the other way round.
- **Ensembles** average the members' fields pixel by pixel on the common fixed grid (not a diffeomorphic mean).

### Lengths are in pixels

A preset's lengths (a step, a B-spline grid, a smoothing, a feature model's `voxel_size`) are numbers of pixels of the
fixed image, its finest axis: a step of 1.2 is 1.2 mm on 1 mm pixels and 1.2 µm on 1 µm pixels. The engine measures the
pair in that pixel and brings the field back to millimeters, so one preset registers a CT and a micrometer organoid
alike. The unit conversion (an OME-Zarr in micrometers read as millimeters) is exact and separate. A `--set` of a length
is in pixels too: `--set final_grid_spacing=8` is a grid of 8 pixels.

The presets were tuned in millimeters on ~2 mm anatomy, so their lengths are half the millimeters they were tuned in:
the B-spline grid of `Elastix#rigid_bspline` is 8 pixels, 16 mm on that anatomy. On the tutorial MR/CT pair (2 mm) the
presets give what they gave in millimeters. FireANTs moves its translation with its own step, `translation_lr`
(pixels), apart from `affine_lr`, the step of the rotation and the matrix, which have no unit.

## IMPACT: registering on what a network sees

Intensity metrics compare gray values, which works when both images show anatomy with the same contrast (CT/CT, MR/MR
of one sequence). Across modalities, the same organ is bright in one image and dark in the other. IMPACT compares
instead the **features** a pretrained network computes from each image, which describe anatomy rather than gray
values.

```text
fixed image ──► network ──► feature maps F(x) ─┐
                                                ├─► distance per voxel (L1, L2, Dice, cosine, NCC) ─► metric
moving image ─► network ──► feature maps M(x) ─┘                                   ▲
      ▲                                                                            │
      └────────────── transform, updated by the optimiser to lower the metric ◄───┘
```

1. **Image.** Each image keeps its own geometry. Before the features are computed, both images are handed over with
   their pixel axes in the same (LPS) order: a network computes its channels along the axes it is given, so a
   flipped or permuted copy of the same anatomy would otherwise give different channels. ConvexAdam on MIND alone
   leaves the axes as they are: it reads both images on the fixed grid, and MIND is no trained network.
2. **Network.** A TorchScript file from [`VBoussot/impact-torchscript-models`](https://huggingface.co/VBoussot/impact-torchscript-models)
   turns an image into a list of feature maps, one per layer, shallow to deep. It normalizes its own input.
3. **Feature maps.** `layers_mask` picks layers by position: `'01'` asks for the first two layers and keeps the
   second, `'1'` keeps the only one. Shallow layers keep texture and edges (half resolution, a receptive field of a
   few pixels); deep layers carry organ-level meaning.
4. **Similarity.** The fixed and moving features are compared pixel by pixel over the channels, optionally after PCA,
   several models or layers summed with their weights.
5. **Optimization.** The engine moves the transform to lower that distance, often together with an intensity term
   (mutual information) and a regularizer.

**Static** extracts each image's features once and registers the feature volumes: fast, and the features never see
the moving image deformed. **Jacobian** recomputes the moving features while optimizing and differentiates the loss
through the network: slower, and the features of the warped image stay consistent with its appearance.

### The feature models the presets use

| Model | File | Size | What it is | Layers used |
|---|---|---|---|---|
| MIND-SSC | `MIND/R1D2_3D.pt` | 15 kB | handcrafted local self-similarity descriptor, radius 1, dilation 2 | 1 layer, 12 channels, full resolution |
| TotalSegmentator MR | `TS/M730.pt` | 123 MB | nnU-Net trained on MRI (`total_mr`, organs) | layer 1: 64 channels at 1/2 resolution; later layers: organ-level features |
| TotalSegmentator CT | `TS/M291.pt` | 125 MB | nnU-Net trained on CT (`total`, organs) | layer 1: 64 channels at 1/2 resolution |
| anatomix | `Anatomix/Anatomix.pt` | 24 MB | contrast-agnostic 3D U-Net trained on synthetic anatomy | 1 layer, 16 channels, full resolution |

They are downloaded once to the Hugging Face cache (`~/.cache/huggingface`) when a preset first needs them.

### Which features for which pair

| Pair | Features that work | Why |
|---|---|---|
| CT / CBCT | early layers (TotalSegmentator layer 1, Jacobian) | the same tissue contrast, degraded: texture and edges carry the alignment |
| MR / CT | deep layers of a segmentation network, plus MIND | contrasts differ; organ-level features do not |
| any pair, no GPU budget for a network | MIND | cheap, contrast-invariant by construction |

## The three engines

| | elastix-IMPACT | FireANTs | ConvexAdam (itk-impact) |
|---|---|---|---|
| Transform | rigid, then B-spline | rigid, affine, then SyN (diffeomorphic) | affine, then a dense field |
| Optimizer | adaptive stochastic gradient descent on random points | Adam, multi-resolution | coarse discrete search, then Adam |
| Similarity | mutual information or IMPACT | local correlation, mutual information or IMPACT | IMPACT |
| IMPACT modes | Static or Jacobian | Static or Jacobian | Static or Jacobian (fine stage) |
| Runs on | CPU, IMPACT metric on a CUDA GPU | GPU (CPU works, slowly) | GPU or CPU |
| Presets | `Elastix#rigid`, `Elastix#rigid_bspline`, `Elastix#impact_static` | `FireANTs#syn`, `FireANTs#impact`, `FireANTs#anatomix`, `FireANTs#impact_mrct` | `ConvexAdam#coarse`, `ConvexAdam#composite`, `ConvexAdam#impact_cbct`, `ConvexAdam#impact_mrct` |

The three engines compute one IMPACT loss: the same models, layers, PCA, feature normalization and distances, each
layer divided by its value when a level starts (`normalize`). elastix and itk-impact share itk-impact's C++
implementation, and FireANTs uses KonfAI's IMPACT measure (`konfai.metric.measure.impact`), tested against it. What
still differs is how each engine samples the image: elastix draws random points, ConvexAdam and FireANTs score the whole grid unless
`voxel_sampling` asks them for random points too.

One unit differs. In ConvexAdam's fine stage, itk-impact sums `L1` and `L2` over the feature channels, to balance its
diffusion regularizer, where elastix and FireANTs average them. `normalize` divides the factor out; with
`normalize: false`, a layer of C channels weighs C times more in that stage.
