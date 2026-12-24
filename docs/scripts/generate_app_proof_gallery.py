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

"""Build image-only ImpactSynth/TotalSegmentator evidence panels.

The SimpleITK extraction API returns one requested plane from each volume.
Compressed sources may still be decompressed internally by the imaging backend.
"""

from __future__ import annotations

import argparse
import colorsys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

PANELS_OUTPUT_DIR = Path(__file__).parents[1] / "source" / "_static" / "apps" / "impact-synth"
IMAGE_SIZE = (422, 350)


@dataclass(frozen=True)
class Plane:
    """One extracted axial plane and its complete source geometry."""

    data: np.ndarray
    size: tuple[int, int, int]
    spacing: tuple[float, float, float]
    origin: tuple[float, float, float]
    direction: tuple[float, ...]
    axial_position: float


def read_axial_plane(path: Path, index: int) -> Plane:
    """Request one Z plane through SimpleITK's extraction API."""
    import SimpleITK as sitk

    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    size = reader.GetSize()
    if len(size) != 3:
        raise ValueError(f"Expected a 3-D scalar image at {path}, got size {size}")
    if not 0 <= index < size[2]:
        raise ValueError(f"Z index {index} is outside [0, {size[2] - 1}] for {path}")
    if reader.GetNumberOfComponents() != 1:
        raise ValueError(f"Expected a scalar image at {path}")
    reader.SetExtractIndex([0, 0, index])
    reader.SetExtractSize([size[0], size[1], 1])
    image = reader.Execute()
    array = np.asarray(sitk.GetArrayFromImage(image)).squeeze().astype(np.float32)
    spacing = np.asarray(reader.GetSpacing(), dtype=np.float64)
    origin = np.asarray(reader.GetOrigin(), dtype=np.float64)
    direction = np.asarray(reader.GetDirection(), dtype=np.float64).reshape(3, 3)
    plane_origin = origin + direction @ np.asarray((0.0, 0.0, index * spacing[2]))
    return Plane(
        data=array,
        size=tuple(int(value) for value in size),
        spacing=tuple(float(value) for value in spacing),
        origin=tuple(float(value) for value in origin),
        direction=tuple(float(value) for value in direction.ravel()),
        axial_position=float(np.dot(direction[:, 2], plane_origin)),
    )


def require_same_grid_plane(name: str, plane: Plane, reference: Plane) -> None:
    """Require identical 3-D geometry and the same extracted physical plane."""
    if plane.size != reference.size or plane.data.shape != reference.data.shape:
        raise ValueError(f"{name} does not share the reference image size")
    for field in ("spacing", "origin", "direction"):
        if not np.allclose(getattr(plane, field), getattr(reference, field)):
            raise ValueError(f"{name} does not share the reference image {field}")
    if not np.isclose(plane.axial_position, reference.axial_position):
        raise ValueError(f"{name} was not read at the reference physical axial position")


def body_crop(ct: np.ndarray, margin: int = 10) -> tuple[int, int, int, int]:
    """Find a shared crop from the CT foreground without loading another plane."""
    foreground = np.isfinite(ct) & (ct > -950)
    y_indices, x_indices = np.where(foreground)
    if not x_indices.size:
        return 0, ct.shape[1], 0, ct.shape[0]
    x0 = max(0, int(x_indices.min()) - margin)
    x1 = min(ct.shape[1], int(x_indices.max()) + margin + 1)
    y0 = max(0, int(y_indices.min()) - margin)
    y1 = min(ct.shape[0], int(y_indices.max()) + margin + 1)
    return x0, x1, y0, y1


def map_crop(crop: tuple[int, int, int, int], source: Plane, target: Plane) -> tuple[int, int, int, int]:
    """Map an axis-aligned XY crop between images using physical coordinates."""
    if not np.allclose(source.direction, target.direction):
        raise ValueError("All proof planes must share the same direction matrix")
    if not np.allclose(np.asarray(source.direction).reshape(3, 3), np.eye(3)):
        raise ValueError("The proof crop mapper requires axis-aligned image directions")
    x0, x1, y0, y1 = crop
    physical = (
        source.origin[0] + x0 * source.spacing[0],
        source.origin[0] + x1 * source.spacing[0],
        source.origin[1] + y0 * source.spacing[1],
        source.origin[1] + y1 * source.spacing[1],
    )
    mapped = (
        round((physical[0] - target.origin[0]) / target.spacing[0]),
        round((physical[1] - target.origin[0]) / target.spacing[0]),
        round((physical[2] - target.origin[1]) / target.spacing[1]),
        round((physical[3] - target.origin[1]) / target.spacing[1]),
    )
    return (
        max(0, mapped[0]),
        min(target.data.shape[1], mapped[1]),
        max(0, mapped[2]),
        min(target.data.shape[0], mapped[3]),
    )


def crop_array(array: np.ndarray, crop: tuple[int, int, int, int]) -> np.ndarray:
    """Apply an XY crop to an array stored in YX order."""
    x0, x1, y0, y1 = crop
    return np.asarray(array[y0:y1, x0:x1])


def window_gray(array: np.ndarray, low: float, high: float) -> Image.Image:
    """Window a scalar array into an 8-bit grayscale image."""
    scaled = np.clip((np.asarray(array, dtype=np.float32) - low) / max(high - low, 1e-6), 0, 1)
    return Image.fromarray(np.asarray(scaled * 255, dtype=np.uint8), mode="L").convert("RGB")


def robust_gray(array: np.ndarray) -> Image.Image:
    """Use a robust MR window while keeping the background black."""
    values = np.asarray(array, dtype=np.float32)
    finite = values[np.isfinite(values)]
    low, high = np.percentile(finite, (1.0, 99.5)) if finite.size else (0.0, 1.0)
    return window_gray(values, float(low), float(high))


def label_color(label: int) -> tuple[int, int, int]:
    """Return a deterministic high-contrast colour for an anatomical label."""
    hue = (label * 0.61803398875) % 1.0
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.72, 0.98)
    return round(red * 255), round(green * 255), round(blue * 255)


def segmentation_overlay(base: Image.Image, labels: np.ndarray) -> Image.Image:
    """Overlay genuine label regions and emphasize their boundaries."""
    label_values = np.asarray(labels, dtype=np.int32)
    output = np.asarray(base.convert("RGB"), dtype=np.float32).copy()
    colour = np.zeros_like(output)
    for label in np.unique(label_values):
        if label > 0:
            colour[label_values == label] = label_color(int(label))
    selected = label_values > 0
    output[selected] = output[selected] * 0.62 + colour[selected] * 0.38
    boundary = selected & (
        (label_values != np.roll(label_values, 1, axis=0))
        | (label_values != np.roll(label_values, -1, axis=0))
        | (label_values != np.roll(label_values, 1, axis=1))
        | (label_values != np.roll(label_values, -1, axis=1))
    )
    output[boundary] = colour[boundary]
    return Image.fromarray(np.asarray(np.clip(output, 0, 255), dtype=np.uint8), mode="RGB")


HEAT_STOPS = np.asarray(
    [
        (8, 29, 88),
        (37, 106, 171),
        (65, 182, 196),
        (254, 217, 118),
        (227, 26, 28),
    ],
    dtype=np.float32,
)


def heat_colours(values: np.ndarray, maximum: float) -> np.ndarray:
    """Map values to a perceptually ordered blue-to-red palette."""
    scaled = np.clip(np.asarray(values, dtype=np.float32) / max(maximum, 1e-6), 0, 1)
    position = scaled * (len(HEAT_STOPS) - 1)
    lower = np.floor(position).astype(np.int32)
    upper = np.minimum(lower + 1, len(HEAT_STOPS) - 1)
    fraction = (position - lower)[..., None]
    return HEAT_STOPS[lower] * (1 - fraction) + HEAT_STOPS[upper] * fraction


def heat_overlay(base: Image.Image, values: np.ndarray, maximum: float, mask: np.ndarray) -> Image.Image:
    """Overlay a quantitative map while retaining anatomical context."""
    output = np.asarray(base.convert("RGB"), dtype=np.float32).copy()
    colour = heat_colours(values, maximum)
    selected = np.asarray(mask, dtype=bool) & np.isfinite(values)
    output[selected] = output[selected] * 0.32 + colour[selected] * 0.68
    return Image.fromarray(np.asarray(np.clip(output, 0, 255), dtype=np.uint8), mode="RGB")


def fit(image: Image.Image) -> Image.Image:
    """Fit a medical plane into the fixed card viewport."""
    contained = ImageOps.contain(image.convert("RGB"), IMAGE_SIZE, method=Image.Resampling.LANCZOS)
    result = Image.new("RGB", IMAGE_SIZE, "#071110")
    result.paste(contained, ((IMAGE_SIZE[0] - contained.width) // 2, (IMAGE_SIZE[1] - contained.height) // 2))
    return result


def save_panels(images: list[tuple[str, Image.Image]], output_dir: Path) -> None:
    """Write image-only App stages; titles, metrics, and legends stay in HTML."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for slug, image in images:
        output = output_dir / f"{slug}.png"
        fit(image).save(output, optimize=True)
        print(f"Wrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mr", type=Path, required=True)
    parser.add_argument("--sct", type=Path, required=True)
    parser.add_argument("--ct", type=Path, required=True)
    parser.add_argument("--segmentation", type=Path, required=True)
    parser.add_argument("--mae-map", type=Path, required=True)
    parser.add_argument("--uncertainty", type=Path, required=True)
    parser.add_argument("--z-index", type=int, default=84)
    parser.add_argument("--uncertainty-z-index", type=int, default=56)
    parser.add_argument(
        "--panels-output-dir",
        type=Path,
        default=PANELS_OUTPUT_DIR,
        help="Directory for six image-only PNG panels (default: docs/source/_static/apps/impact-synth).",
    )
    args = parser.parse_args()

    mr = read_axial_plane(args.mr, args.z_index)
    sct = read_axial_plane(args.sct, args.z_index)
    ct = read_axial_plane(args.ct, args.z_index)
    segmentation = read_axial_plane(args.segmentation, args.z_index)
    mae = read_axial_plane(args.mae_map, args.z_index)
    uncertainty = read_axial_plane(args.uncertainty, args.uncertainty_z_index)
    for name, plane in (("MR", mr), ("sCT", sct), ("segmentation", segmentation), ("MAE", mae)):
        require_same_grid_plane(name, plane, ct)
    if not np.allclose(uncertainty.direction, ct.direction):
        raise ValueError("Uncertainty does not share the CT direction matrix")
    if not np.isclose(uncertainty.axial_position, ct.axial_position):
        raise ValueError("Uncertainty was not read at the CT physical axial position")

    crop = body_crop(ct.data)
    uncertainty_crop = map_crop(crop, ct, uncertainty)
    mr_array = crop_array(mr.data, crop)
    sct_array = crop_array(sct.data, crop)
    ct_array = crop_array(ct.data, crop)
    segmentation_array = crop_array(segmentation.data, crop)
    mae_array = crop_array(mae.data, crop)
    uncertainty_array = crop_array(uncertainty.data, uncertainty_crop)

    ct_image = window_gray(ct_array, -250, 450)
    sct_image = window_gray(sct_array, -250, 450)
    mr_image = robust_gray(mr_array)
    mae_max = max(1.0, float(np.percentile(mae_array[np.isfinite(mae_array)], 99.0)))
    body = ct_array > -950
    mae_image = heat_overlay(ct_image, mae_array, mae_max, body)
    uncertainty_max = max(
        1.0,
        float(np.percentile(uncertainty_array[np.isfinite(uncertainty_array)], 99.0)),
    )
    uncertainty_base = mr_image.resize(
        (uncertainty_array.shape[1], uncertainty_array.shape[0]),
        Image.Resampling.BILINEAR,
    )
    uncertainty_mask = Image.fromarray(np.asarray(body * 255, dtype=np.uint8), mode="L").resize(
        (uncertainty_array.shape[1], uncertainty_array.shape[0]),
        Image.Resampling.NEAREST,
    )
    uncertainty_image = heat_overlay(
        uncertainty_base,
        uncertainty_array,
        uncertainty_max,
        np.asarray(uncertainty_mask) > 0,
    )
    segmentation_image = segmentation_overlay(sct_image, segmentation_array)

    save_panels(
        [
            ("mr-input", mr_image),
            ("synthetic-ct", sct_image),
            ("reference-ct", ct_image),
            ("totalsegmentator", segmentation_image),
            ("mae-map", mae_image),
            ("uncertainty-map", uncertainty_image),
        ],
        args.panels_output_dir,
    )


if __name__ == "__main__":
    main()
