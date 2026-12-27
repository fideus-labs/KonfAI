# Copyright (c) 2026 Fideus Labs LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""Render the panels the examples overview shows, from real runs on real data.

The segmentation panels take the ImpactSeg prediction the shipped example wrote, over its input CT. The
fold panels take a registered cohort and the volumes a TRANSFORM run reduced it to.

    pixi run --environment dev python docs/scripts/generate_examples_gallery.py \\
        --cohort <registered cohort> --folded <reduced volumes>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs" / "source" / "_static" / "gallery" / "capabilities"
SIZE = 460
BACKGROUND = "#121819"
WINDOW = (-200.0, 400.0)

# Distinct hues for a label overlay, sampled to stay legible on a dark CT.
LABEL_COLOURS = np.array(
    [
        [0, 0, 0],
        [63, 220, 195],
        [143, 201, 236],
        [183, 165, 245],
        [245, 156, 144],
        [247, 201, 106],
        [126, 231, 135],
        [236, 148, 209],
        [255, 255, 255],
        [120, 200, 255],
        [255, 180, 120],
        [180, 255, 180],
    ],
    dtype=np.uint8,
)


def middle_slice(path: Path, index: int | None = None) -> np.ndarray:
    """One axial plane of a volume, as a float array."""
    volume = sitk.GetArrayFromImage(sitk.ReadImage(str(path)))
    return volume[volume.shape[0] // 2 if index is None else index].astype(np.float32)


def to_rgb(plane: np.ndarray, window: tuple[float, float] = WINDOW) -> np.ndarray:
    low, high = window
    grey = np.clip((plane - low) / (high - low), 0.0, 1.0)
    return (np.stack([grey] * 3, axis=-1) * 255).astype(np.uint8)


def overlay_labels(rgb: np.ndarray, labels: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """Paint a label map over a greyscale plane, one hue per label."""
    out = rgb.astype(np.float32)
    for value in np.unique(labels):
        if value == 0:
            continue
        colour = LABEL_COLOURS[int(value) % len(LABEL_COLOURS)].astype(np.float32)
        mask = labels == value
        out[mask] = (1 - alpha) * out[mask] + alpha * colour
    return out.astype(np.uint8)


def save(rgb: np.ndarray, name: str) -> Path:
    """Square-pad to SIZE on the viewport background, so the panels line up."""
    image = Image.fromarray(rgb)
    image.thumbnail((SIZE, SIZE), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (SIZE, SIZE), BACKGROUND)
    canvas.paste(image, ((SIZE - image.width) // 2, (SIZE - image.height) // 2))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / name
    canvas.save(path, optimize=True)
    print(f"  {path.relative_to(ROOT)}")
    return path


def segmentation_panels(example: Path) -> None:
    """A real ImpactSeg prediction over its input CT."""
    ct = middle_slice(example / "Dataset" / "1PC006" / "CT.mha")
    prediction = middle_slice(example / "Output" / "ImpactSeg-coarse-3d" / "Output" / "P000" / "Output.mha")
    save(to_rgb(ct), "seg-input.png")
    save(overlay_labels(to_rgb(ct), prediction.astype(np.int32)), "seg-output.png")
    print(f"  labels predicted: {sorted(int(v) for v in np.unique(prediction) if v)}")


def fold_panels(cohort: Path, folded: Path) -> None:
    """A cohort folded four ways, from a TRANSFORM run over volumes that really correspond.

    The cohort must be REGISTERED, not merely resampled onto one grid. Folding cases that
    only overlap produces a volume that looks plausible and means nothing, which is the
    artefact `config_guide/transform` warns about.
    """
    reference = next(iter(sorted(cohort.iterdir())))
    save(to_rgb(middle_slice(reference / "CT.mha")), "fold-source.png")
    median = middle_slice(folded / "ct_median" / "CT.mha")
    save(to_rgb(median), "fold-median.png")

    spread = middle_slice(folded / "ct_std" / "CT.mha")
    scaled = spread / max(float(np.percentile(spread, 99)), 1e-6)
    heat = np.clip(np.stack([scaled, scaled * 0.45, 1 - scaled], axis=-1), 0, 1)
    save((heat * 255).astype(np.uint8), "fold-std.png")

    grey = to_rgb(median)
    vote = middle_slice(folded / "seg_vote" / "SEG.mha")
    mean = middle_slice(folded / "seg_mean" / "SEG.mha")
    save(overlay_labels(grey, vote.astype(np.int32)), "fold-vote.png")
    save(overlay_labels(grey, np.rint(mean).astype(np.int32)), "fold-labelmean.png")
    print(f"  Vote keeps {len(np.unique(vote))} labels; Mean holds {len(np.unique(mean))} distinct values")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, default=ROOT / "examples")
    parser.add_argument("--cohort", type=Path, help="A REGISTERED cohort, one folder per case.")
    parser.add_argument(
        "--folded", type=Path, help="Where the Reduce runs wrote ct_median, ct_std, seg_vote, seg_mean."
    )
    args = parser.parse_args()

    print("segmentation")
    segmentation_panels(args.examples / "ImpactSeg")
    if args.cohort and args.folded:
        print("cohort folds")
        fold_panels(args.cohort, args.folded)


if __name__ == "__main__":
    main()
