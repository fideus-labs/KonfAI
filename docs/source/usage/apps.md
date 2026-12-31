# Run a published app

An app is a trained model that you run with one command. This page segments an image into 11 body regions, then shows how
to pick another app.

## First command

{doc}`Install KonfAI <../getting-started/installation>`, then:

```bash
konfai-apps infer HCedric/IMPACTSeg:coarse-3d -i ./scan.nii.gz -o ./Output --gpu 0
```

Replace `./scan.nii.gz` with your CT, MR or CBCT. Without an NVIDIA card, write `--cpu 1` instead of `--gpu 0`: it works,
and takes longer. The first run also downloads the model.

The result is `Output/ImpactSeg-coarse-3d/Output/P000/Output.mha`. Open it over your image in 3D Slicer. The command prints
this path when it ends.

The 11 labels are: 1 subcutaneous tissue, 2 muscle, 3 abdominal cavity, 4 thoracic cavity, 5 bones, 6 glands,
7 pericardium, 8 breast implant, 9 mediastinum, 10 spinal cord, 11 brain.

```{note}
An app runs its own Python code and installs what it needs: use apps from people you trust.
`KONFAI_APPS_INSTALL_REQUIREMENTS=0` leaves the installation to you.
```

## A folder of images

Give a folder, or several files after one `-i`:

```bash
konfai-apps infer HCedric/IMPACTSeg:coarse-3d -i ./scans -o ./Output --gpu 0
```

Each image is a case, numbered in the order of the file names: `P000` is the first, `P001` the second. Each result is in
`Output/ImpactSeg-coarse-3d/Output/P000/`, `P001/`… and the command lists them all.

For an app that reads two images of the same patient, repeat `-i`, once per image: `-i t1.nii.gz -i t2.nii.gz`.

`--output-format nii.gz` writes NIfTI files instead of `.mha`.

## Which app for what

| To get | From | App | Graphics memory |
| --- | --- | --- | --- |
| 11 body regions | CT, MR, CBCT | `HCedric/IMPACTSeg:coarse-3d` | 0.9 GiB |
| 126 structures | CT, MR, CBCT | `HCedric/IMPACTSeg:fine-3d` | 8.6 GB |
| the same, lighter | CT, MR, CBCT | `HCedric/IMPACTSeg:fine-2.5d` | 5.5 GB |
| 117 structures | CT | `VBoussot/TotalSegmentator-KonfAI:total` | 9.4 GiB |
| the same, coarser and lighter | CT | `VBoussot/TotalSegmentator-KonfAI:total-3mm` | 7.7 GiB |
| 50 structures | MR, CT | `VBoussot/TotalSegmentator-KonfAI:total_mr` | 7.7 GiB |
| 40 structures | MR, CT | `VBoussot/MRSegmentator-KonfAI:MRSegmentator` | 12.3 GiB |
| jaws, teeth, mandibular canal | CT, CBCT | `VBoussot/DentalSegmentator-KonfAI:DentalSegmentator` | 10.2 GiB |
| a synthetic CT | MR | `VBoussot/ImpactSynth:MR` | fits itself to the card, from 8 GB |
| a synthetic CT | CBCT | `VBoussot/ImpactSynth:CBCT` | fits itself to the card, from 8 GB |
| one lesion, from clicks or a box | CT, MR, PET | `HCedric/IMPACT-Seg-Lesion:IMPACT-Seg-Lesion` | 1.2 GiB |
| two images aligned | any pair | {doc}`registration` | see that page |

The memory is the peak on one CT of 512 × 512 pixels and 325 slices, on a card of 24 GB; on 531 slices for `fine-3d` and
`fine-2.5d`, on 64 for IMPACT-Seg-Lesion, and on a CBCT of 308 × 307 × 88 pixels for DentalSegmentator. KonfAI takes
larger batches when the card has room, so a smaller card needs less. The page of each app in
[the repository](https://github.com/fideus-labs/KonfAI/tree/main/apps) says more.

The [Apps page](https://fideus-labs.github.io/KonfAI/apps.html) shows every published app, among them other authors'
methods ported to KonfAI, such as SynthSeg, MedSAM2 and nnInteractive. In a terminal:

```bash
konfai-apps list VBoussot/ImpactSynth       # the apps of a repository
konfai-apps show VBoussot/ImpactSynth:MR    # what one app does, needs and lets you change
```

## When it does not fit on the graphics card

KonfAI first tries by itself with fewer patches at a time. If the run still ends with `out of GPU memory`, try in this
order:

1. a lighter app of the table above;
2. `--ensemble 1`: one model instead of the five that several apps combine;
3. `--batch-size 1`;
4. `--cpu 1`: slower, in the memory of the computer.

## Score a result

With a reference for the same image, `eval` compares the two:

```bash
konfai-apps eval HCedric/IMPACTSeg:coarse-3d \
  -i ./Output/ImpactSeg-coarse-3d/Output/P000/Output.mha --gt ./reference.nii.gz -o ./Scores
```

The scores are in `Scores/ImpactSeg-coarse-3d/Metric_TRAIN.json`: the Dice of each label for a segmentation. The reference
must use the label numbers of the app; those of other apps are under `terminology` in their `app.json`. For a synthetic
CT, give the real CT as `--gt`.

With several cases, give the results after one `-i` and the references after one `--gt`, in the same order.

## Go further

| To | See |
| --- | --- |
| Look for errors in a result, without a reference | {doc}`scout` |
| Estimate the uncertainty of a result, combine apps, change a setting | {doc}`../reference/cli` |
| Run in 3D Slicer (5.10 or later) | Install **PyTorch** and **KonfAI** from its Extensions Manager ([SlicerKonfAI](https://github.com/vboussot/SlicerKonfAI)); for a registration, **ImpactReg** |
| Run on another machine | {doc}`../reference/app-server-api` |
| Read an OME-Zarr image from object storage | {doc}`../reference/components/storage-backends` |
| Run without a network | `konfai-apps download APP` first, once |
| Keep the same version | `owner/repository@revision:app`. Without a revision, KonfAI takes the one of its own version, then `main` |
| Run it cell by cell, with an image to download | the [notebooks](../examples/index.md) |
| Publish your own model | {doc}`packaging-apps` |
