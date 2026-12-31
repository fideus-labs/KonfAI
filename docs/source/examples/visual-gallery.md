# Results on real data

Every picture on this page is what KonfAI wrote from a real, public image. Click one to open it.

<div class="kf-gallery-marker" aria-hidden="true"></div>

<nav class="kf-gallery-nav" aria-label="On this page">
  <strong>On this page</strong>
  <a href="#gallery-registration">Registration</a>
  <a href="#gallery-scale">A very large image</a>
  <a href="#gallery-transforms">Transforms</a>
  <a href="#gallery-augmentations">Augmentations</a>
  <a href="#gallery-provenance">Sources</a>
</nav>

(gallery-registration)=
## Registration

An MR aligned to a CT with `ConvexAdam#composite`. {doc}`../usage/registration` gives the commands.

<ul class="kf-example-grid kf-example-grid--registration" aria-label="Executed deformable-registration stages">
  <li><figure class="kf-example-card"><a class="kf-example-media" href="../_static/apps/impact-reg/moving-before.png" aria-label="Open the moving MR before registration"><img src="../_static/apps/impact-reg/moving-before.png" alt="The real moving MR before registration, with fixed CT contours exposing the controlled offset." width="422" height="350" loading="lazy" decoding="async"></a><figcaption><span class="kf-example-step">01 · INPUT</span><strong>Moving MR: before</strong><span>Fixed-CT contours expose the controlled offset</span><span class="kf-example-stats">NCC 0.129 · MAE 106.11</span></figcaption></figure></li>
  <li><figure class="kf-example-card"><a class="kf-example-media" href="../_static/apps/impact-reg/fixed-ct.png" aria-label="Open the fixed CT target"><img src="../_static/apps/impact-reg/fixed-ct.png" alt="The real fixed CT target defining the output grid." width="422" height="350" loading="lazy" decoding="async"></a><figcaption><span class="kf-example-step">02 · REFERENCE</span><strong>Fixed CT target</strong><span>Reference geometry and output grid</span><span class="kf-example-stats">222 × 226 × 124 · 2 MM GRID</span></figcaption></figure></li>
  <li><figure class="kf-example-card"><a class="kf-example-media" href="../_static/apps/impact-reg/moved-after.png" aria-label="Open the moved MR after registration"><img src="../_static/apps/impact-reg/moved-after.png" alt="The moved MR produced by ConvexAdam Composite on the fixed CT grid." width="422" height="350" loading="lazy" decoding="async"></a><figcaption><span class="kf-example-step">03 · OUTPUT</span><strong>Moved MR: after</strong><span>ConvexAdam#composite output on the fixed grid</span><span class="kf-example-stats">NCC 0.937 · MAE 21.09</span></figcaption></figure></li>
  <li><figure class="kf-example-card"><a class="kf-example-media" href="../_static/apps/impact-reg/displacement-field.png" aria-label="Open the physical displacement field"><img src="../_static/apps/impact-reg/displacement-field.png" alt="The three-component physical displacement field with magnitude and sampled vectors." width="422" height="350" loading="lazy" decoding="async"></a><figcaption><span class="kf-example-step">04 · FIELD</span><strong>Displacement field</strong><span>Three physical components with sampled vectors</span><span class="kf-example-stats">MEAN 23.06 MM · P95 25.55 MM</span></figcaption></figure></li>
</ul>

The MR was moved on purpose, by changing its position only. NCC is the correlation with the MR in place (1 is perfect), MAE
the mean difference with it.

(gallery-scale)=
## A very large image

```{raw} html
:file: ../_includes/scale-figure.html
```

Specimen `822175` of the AIND ExaSPIM project (CC BY 4.0), over a billion pixels, stored as OME-Zarr. KonfAI read one coarse
plane, one region at full resolution and the same region of the mask. {doc}`../usage/large-images` says how to do it with
yours.

(gallery-transforms)=
## Transforms

They prepare an image before the network sees it, in a training as in a prediction. The images below are one slice of an
abdominal CT.

<ul class="kf-example-grid" aria-label="Deterministic transform examples on one real abdominal CT plane">
  <li><figure class="kf-example-card"><a class="kf-example-media" href="../_static/gallery/transforms/source.png" aria-label="Open the source CT plane"><img src="../_static/gallery/transforms/source.png" alt="The real abdominal CT source plane before deterministic transforms." width="512" height="512" loading="lazy" decoding="async"></a><figcaption><strong>Source</strong><span>Real paired abdominal CT · unchanged HU</span><span class="kf-example-stats">MIN −1024.00 · MEAN −586.57 · MAX 979.32</span></figcaption></figure></li>
  <li><figure class="kf-example-card"><a class="kf-example-media" href="../_static/gallery/transforms/clip.png" aria-label="Open the Clip output"><img src="../_static/gallery/transforms/clip.png" alt="Clip output in the same display window, with intensities above 100 HU flattened so bright bone disappears." width="512" height="512" loading="lazy" decoding="async"></a><figcaption><strong>Clip</strong><span>Values above 100 HU flattened · same display window</span><span class="kf-example-stats">MIN −1000.00 · MEAN −575.52 · MAX 100.00</span></figcaption></figure></li>
  <li><figure class="kf-example-card"><a class="kf-example-media" href="../_static/gallery/transforms/normalize.png" aria-label="Open the Normalize output"><img src="../_static/gallery/transforms/normalize.png" alt="Normalize output mapped to the numerical range minus one to one." width="512" height="512" loading="lazy" decoding="async"></a><figcaption><strong>Normalize</strong><span>Target numerical range [−1, 1]</span><span class="kf-example-stats">MIN −1.00 · MEAN −0.23 · MAX 1.00</span></figcaption></figure></li>
  <li><figure class="kf-example-card"><a class="kf-example-media" href="../_static/gallery/transforms/standardize.png" aria-label="Open the Standardize output"><img src="../_static/gallery/transforms/standardize.png" alt="Standardize output centered at zero and scaled by its standard deviation." width="512" height="512" loading="lazy" decoding="async"></a><figcaption><strong>Standardize</strong><span>Automatic mean and standard deviation</span><span class="kf-example-stats">MIN −0.87 · MEAN 0.00 · MAX 3.11</span></figcaption></figure></li>
  <li><figure class="kf-example-card"><a class="kf-example-media" href="../_static/gallery/transforms/resample-shape.png" aria-label="Open the shape-resample output"><img src="../_static/gallery/transforms/resample-shape.png" alt="Resample output on a 220 by 220 grid." width="512" height="512" loading="lazy" decoding="async"></a><figcaption><strong>Resample to shape</strong><span>219 × 222 → 220 × 220 pixels</span><span class="kf-example-stats">OUTPUT GRID 220 × 220</span></figcaption></figure></li>
  <li><figure class="kf-example-card"><a class="kf-example-media" href="../_static/gallery/transforms/resample-spacing.png" aria-label="Open the spacing-resample output"><img src="../_static/gallery/transforms/resample-spacing.png" alt="Resample output showing the anisotropic target spacing." width="512" height="512" loading="lazy" decoding="async"></a><figcaption><strong>Resample spacing</strong><span>0.80 × 0.80 → 1.25 × 0.55 mm</span><span class="kf-example-stats">GEOMETRY-AWARE INTERPOLATION</span></figcaption></figure></li>
  <li><figure class="kf-example-card"><a class="kf-example-media" href="../_static/gallery/transforms/padding.png" aria-label="Open the Padding output"><img src="../_static/gallery/transforms/padding.png" alt="Padding output with an expanded image grid." width="512" height="512" loading="lazy" decoding="async"></a><figcaption><strong>Padding</strong><span>Constant −1 border around the source grid</span><span class="kf-example-stats">[28, 28, 18, 18] PIXELS</span></figcaption></figure></li>
  <li><figure class="kf-example-card"><a class="kf-example-media" href="../_static/gallery/transforms/crop.png" aria-label="Open the Crop output"><img src="../_static/gallery/transforms/crop.png" alt="Crop output restricted to the configured central region." width="512" height="512" loading="lazy" decoding="async"></a><figcaption><strong>Crop</strong><span>Configured central ROI with geometry update</span><span class="kf-example-stats">ROI 177 × 178 PIXELS</span></figcaption></figure></li>
  <li><figure class="kf-example-card"><a class="kf-example-media" href="../_static/gallery/transforms/permute.png" aria-label="Open the Permute output"><img src="../_static/gallery/transforms/permute.png" alt="Permute output after swapping the two spatial axes." width="512" height="512" loading="lazy" decoding="async"></a><figcaption><strong>Permute axes</strong><span>Swap the two spatial dimensions</span><span class="kf-example-stats">219 × 222 → 222 × 219</span></figcaption></figure></li>
  <li><figure class="kf-example-card"><a class="kf-example-media" href="../_static/gallery/transforms/gradient.png" aria-label="Open the Gradient output"><img src="../_static/gallery/transforms/gradient.png" alt="Gradient magnitude output exposing spatial anatomical edges." width="512" height="512" loading="lazy" decoding="async"></a><figcaption><strong>Gradient</strong><span>Spatial edge magnitude</span><span class="kf-example-stats">MIN 0.01 · MEAN 0.71 · MAX 1.40</span></figcaption></figure></li>
</ul>

The config that writes some of them:

```yaml
groups_dest:
  CT:
    transforms:
      Clip:
        min_value: -1000
        max_value: 100
      Normalize:
        min_value: -1
        max_value: 1
        inverse: true
      Resample:
        spacing: [1.25, 0.55]
        inverse: true
      Padding:
        padding: [28, 28, 18, 18]
        mode: constant:-1
```

{doc}`../reference/components/transforms` lists every transform.

(gallery-augmentations)=
## Augmentations

They change the image at random during a training. All the patches of a case get the same change, and a mask follows the
geometry of its image.

<ul class="kf-example-grid" aria-label="Sampled augmentation examples on one real abdominal CT plane">
  <li><figure class="kf-example-card"><a class="kf-example-media" href="../_static/gallery/augmentations/source.png" aria-label="Open the augmentation source"><img src="../_static/gallery/augmentations/source.png" alt="The clipped and normalized source used for every sampled augmentation." width="512" height="512" loading="lazy" decoding="async"></a><figcaption><strong>Source</strong><span>Shared clipped and normalized reference</span><span class="kf-example-stats">FIXED DOCUMENTATION SEEDS</span></figcaption></figure></li>
  <li><figure class="kf-example-card"><a class="kf-example-media" href="../_static/gallery/augmentations/flip.png" aria-label="Open the Flip output"><img src="../_static/gallery/augmentations/flip.png" alt="The source after a sampled horizontal Flip augmentation." width="512" height="512" loading="lazy" decoding="async"></a><figcaption><strong>Flip</strong><span>Deterministic horizontal sample</span><span class="kf-example-stats">f_prob [0, 1]</span></figcaption></figure></li>
  <li><figure class="kf-example-card"><a class="kf-example-media" href="../_static/gallery/augmentations/rotate.png" aria-label="Open the Rotate output"><img src="../_static/gallery/augmentations/rotate.png" alt="The source after an 18 degree Rotate augmentation." width="512" height="512" loading="lazy" decoding="async"></a><figcaption><strong>Rotate</strong><span>Spatial transform shared across the case</span><span class="kf-example-stats">a_min 18° · a_max 18°</span></figcaption></figure></li>
  <li><figure class="kf-example-card"><a class="kf-example-media" href="../_static/gallery/augmentations/brightness.png" aria-label="Open the Brightness output"><img src="../_static/gallery/augmentations/brightness.png" alt="The source after a sampled Brightness augmentation." width="512" height="512" loading="lazy" decoding="async"></a><figcaption><strong>Brightness</strong><span>Sampled intensity offset</span><span class="kf-example-stats">b_std 0.35</span></figcaption></figure></li>
  <li><figure class="kf-example-card"><a class="kf-example-media" href="../_static/gallery/augmentations/contrast.png" aria-label="Open the Contrast output"><img src="../_static/gallery/augmentations/contrast.png" alt="The source after a sampled Contrast augmentation." width="512" height="512" loading="lazy" decoding="async"></a><figcaption><strong>Contrast</strong><span>Sampled intensity scale</span><span class="kf-example-stats">c_std 0.75</span></figcaption></figure></li>
  <li><figure class="kf-example-card"><a class="kf-example-media" href="../_static/gallery/augmentations/noise.png" aria-label="Open the Noise output"><img src="../_static/gallery/augmentations/noise.png" alt="The source after a Noise augmentation sampled below a 55 percent maximum diffusion timestep." width="512" height="512" loading="lazy" decoding="async"></a><figcaption><strong>Noise</strong><span>Sampled below a 55% timestep ceiling</span><span class="kf-example-stats">n_std 0.65 · prob 0.55</span></figcaption></figure></li>
  <li><figure class="kf-example-card"><a class="kf-example-media" href="../_static/gallery/augmentations/cutout.png" aria-label="Open the CutOUT output"><img src="../_static/gallery/augmentations/cutout.png" alt="The source after a rectangular CutOUT augmentation." width="512" height="512" loading="lazy" decoding="async"></a><figcaption><strong>CutOUT</strong><span>Rectangular region replaced by −1</span><span class="kf-example-stats">cutout_size 0.34</span></figcaption></figure></li>
</ul>

A config that uses three of them:

```yaml
Dataset:
  augmentations:
    SpatialAndIntensity:
      nb: 1
      data_augmentations:
        Rotate:
          a_min: -18
          a_max: 18
          prob: 0.5
        Contrast:
          c_std: 0.75
          prob: 0.3
        Noise:
          n_std: 0.65
          prob: 0.55
```

`prob` is the chance to apply one, except for `Noise`, where it sets how strong the noise can be.

(gallery-provenance)=
## Sources

| Pictures | Case | License |
| --- | --- | --- |
| Transforms, augmentations | `1ABB124`, SynthRAD 2025 Task 1 | CC BY-NC 4.0 |
| Registration | `1ABB123`, SynthRAD 2025 Task 1 | CC BY-NC 4.0 |
| Very large image | `822175`, AIND ExaSPIM | CC BY 4.0 |

The <a href="../_static/apps/ASSET_PROVENANCE.md">provenance file</a> lists every picture with its source, the version of
KonfAI and its hash. {doc}`../development` gives the scripts that write them.
