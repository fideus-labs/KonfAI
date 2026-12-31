# Register two images

IMPACT-Reg aligns a **moving** image to a **fixed** image using a published registration
preset. The fixed image defines the output grid. This guide runs an existing preset;
{doc}`../examples/registration` shows how to train a registration model.

## Install and choose a preset

```bash
python -m pip install impact-reg-konfai
impact-reg-konfai list
impact-reg-konfai show Elastix#rigid_bspline
```

`list` gives the available presets. `show` describes one preset's engine, requirements
and adjustable parameters. The first run downloads its models and engine dependencies.
The installation requirements differ between elastix, ConvexAdam and FireANTs; consult
the [IMPACT-Reg installation guide](https://github.com/fideus-labs/KonfAI/blob/main/apps/impact_reg/docs/troubleshooting.md)
before changing engines.

## Register the pair

For a moving image and its fixed reference:

```bash
impact-reg-konfai register Elastix#rigid_bspline \
  -f ./fixed.mha -m ./moving.mha \
  -o ./Registration --cpu 1
```

Replace the paths with your pair. This preset runs on CPU. For a feature-based
MR/CT registration, inspect `Elastix#impact_static` with `show` and use `--gpu 0`.
When the CT includes a table or anatomy outside the MR field of view, supply its body
mask with `--fixed-mask ./ct_body.nii.gz` to restrict the metric region.

For a single pair, inspect:

- `Registration/P000/Moved.<ext>`: the moving image resampled onto the fixed grid;
- `Registration/P000/Transform.h5`: the transform used to produce it;
- `register.json` under the output directory: the record of the run.

Overlay the moved and fixed images and check anatomical alignment. Use the
[evaluation guide](https://github.com/fideus-labs/KonfAI/blob/main/apps/impact_reg/docs/evaluation.md)
when you have reference labels or landmarks.

## Apply the transform to labels

Use the original moving-side labels. `--labels` selects nearest-neighbour interpolation:

```bash
impact-reg-konfai apply \
  --transform ./Registration/P000/Transform.h5 \
  -f ./fixed.mha -i ./moving_labels.mha \
  --labels -o ./WarpedLabels
```

`--fill` is the value of the moved image where the moving image has no data: `0` by default, `--fill -1000` for a CT.

## Large images and microscopy

The command is the same. For two OME-Zarr stores:

```bash
impact-reg-konfai register FireANTs#syn \
  -f ./fixed.ome.zarr -m ./moving.ome.zarr \
  -o ./Registration --gpu 0
```

- **Resolution.** The result is on the full grid of the fixed image, `Moved.ome.zarr` with its pyramid. A pair that fits on
  the card is registered whole. A larger one is registered at full resolution too, by reading only the pieces it needs.
- **Units.** Pixel sizes written in micrometres in the store are read as such.
- **Presets.** Start with `FireANTs#syn`. `Elastix#rigid_bspline` and `ConvexAdam#composite` are faster. The `impact` presets
  use networks trained on medical images.

Measured on a mouse brain at 40 µm, 514 × 1331 × 1775 pixels, registered in tiles on a card of 24 GB:

| Preset | Time |
| --- | --- |
| `Elastix#rigid_bspline` | 7 min 15 s |
| `ConvexAdam#composite` | 9 min 40 s |
| `FireANTs#syn` | 48 min |

Plan 25 to 39 GB of memory at that size, and under 17 GB for the same brain at 80 µm. On disk, the transform alone took
29 GB, and the temporary files up to 78 GB. `register` checks the free space before it
starts; `--tmp-dir` puts the temporary files on a larger disk.

The [large-image guide](https://github.com/fideus-labs/KonfAI/blob/main/apps/impact_reg/docs/large-images.md) explains the
routes and how to choose one with `--out-of-core`.

## Combine several presets

Several presets can be listed in one `register` command. Their displacement fields are
averaged; `--uncertainty` keeps every preset's field beside the result, in
`<case>/InferenceStack.mha`, for `impact-reg-konfai uncertainty`.
Field disagreement measures variation between those registrations, not registration accuracy.

## Choose the next step

- [Presets](https://github.com/fideus-labs/KonfAI/blob/main/apps/impact_reg/docs/presets.md):
  choose an engine and feature model for your image pair.
- [Parameters](https://github.com/fideus-labs/KonfAI/blob/main/apps/impact_reg/docs/parameters.md):
  change a preset with `--set`.
- [IMPACT-Reg notebook](https://github.com/fideus-labs/KonfAI/blob/main/examples/ImpactReg/register_demo.ipynb):
  download a demo pair and inspect its registration.
