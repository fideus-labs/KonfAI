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

"""Write the three panels of the documentation's OME-Zarr regional-read figure, from a real ExaSPIM case.

The figure itself is HTML in the pages that show it; this prints the numbers it quotes.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from konfai.utils.dataset import Dataset
from konfai.utils.ome_zarr import get_ome_zarr_info
from PIL import Image, ImageDraw

OUTPUT = Path(__file__).parents[1] / "source" / "_static" / "gallery"


def robust_gray(array: np.ndarray) -> Image.Image:
    """Render sparse microscopy intensities with a robust logarithmic window."""
    values = np.asarray(array, dtype=np.float32)
    positive = values[values > 0]
    if not positive.size:
        return Image.new("L", (values.shape[1], values.shape[0]))
    low, high = np.percentile(positive, (2.0, 99.7))
    scaled = np.clip((values - low) / max(float(high - low), 1.0), 0, 1)
    scaled = np.log1p(12 * scaled) / math.log(13)
    return Image.fromarray(np.asarray(scaled * 255, dtype=np.uint8), mode="L")


def read_plane(
    dataset: Dataset,
    group: str,
    case: str,
    z: int,
    y: slice = slice(None),
    x: slice = slice(None),
) -> np.ndarray:
    """Read one bounded CZYX window through KonfAI's public dataset API."""
    data, _ = dataset.read_data_slice(
        group,
        case,
        (slice(None), slice(z, z + 1), y, x),
    )
    return np.asarray(data[0, 0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Dataset root containing case directories.")
    parser.add_argument("--case", default="822175")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Folder the three panels are written to.")
    args = parser.parse_args()

    fine = Dataset(args.root, "omezarr")
    coarse = Dataset(args.root, "omezarr@1")
    shape0, _ = fine.get_infos("Volume", args.case)
    shape1, _ = coarse.get_infos("Volume", args.case)
    store = args.root / args.case / "Volume.ome.zarr"
    info0 = get_ome_zarr_info(store, level=0)

    z0 = shape0[1] // 2
    z1 = min(shape1[1] - 1, round((z0 + 0.5) * shape1[1] / shape0[1] - 0.5))
    patch_size = 512
    y0 = min(max(0, shape0[2] // 2 - patch_size // 2), shape0[2] - patch_size)
    x0 = min(max(0, shape0[3] // 2 - patch_size // 2), shape0[3] - patch_size)

    overview = read_plane(coarse, "Volume", args.case, z1)
    patch = read_plane(
        fine,
        "Volume",
        args.case,
        z0,
        slice(y0, y0 + patch_size),
        slice(x0, x0 + patch_size),
    )
    mask = read_plane(
        fine,
        "Mask",
        args.case,
        z0,
        slice(y0, y0 + patch_size),
        slice(x0, x0 + patch_size),
    )

    overview_image = robust_gray(overview).convert("RGB")
    overview_draw = ImageDraw.Draw(overview_image)
    scale_y = shape0[2] / shape1[2]
    scale_x = shape0[3] / shape1[3]
    overview_box = (
        round(x0 / scale_x),
        round(y0 / scale_y),
        round((x0 + patch_size) / scale_x),
        round((y0 + patch_size) / scale_y),
    )
    overview_draw.rounded_rectangle(overview_box, radius=4, outline="#2ce0d1", width=4)

    patch_image = robust_gray(patch).convert("RGB")
    patch_draw = ImageDraw.Draw(patch_image)
    chunk_z, chunk_y, chunk_x = (int(axis_chunks[0]) for axis_chunks in info0["chunks"])
    for boundary in range(((x0 // chunk_x) + 1) * chunk_x, x0 + patch_size, chunk_x):
        patch_draw.line((boundary - x0, 0, boundary - x0, patch_size), fill="#2ce0d1", width=2)
    for boundary in range(((y0 // chunk_y) + 1) * chunk_y, y0 + patch_size, chunk_y):
        patch_draw.line((0, boundary - y0, patch_size, boundary - y0), fill="#2ce0d1", width=2)

    overlay = np.asarray(robust_gray(patch).convert("RGB"), dtype=np.float32)
    selected = mask > 0
    tint = np.zeros_like(overlay)
    tint[..., 0], tint[..., 1], tint[..., 2] = 24, 210, 192
    overlay[selected] = 0.6 * overlay[selected] + 0.4 * tint[selected]
    overlay_image = Image.fromarray(np.asarray(np.clip(overlay, 0, 255), dtype=np.uint8), mode="RGB")

    args.output.mkdir(parents=True, exist_ok=True)
    for name, image in (("overview", overview_image), ("region", patch_image), ("mask", overlay_image)):
        path = args.output / f"scale-{name}.webp"
        image.save(path, quality=90, method=6)
        print(f"Wrote {path} ({image.width} x {image.height})")

    raw_volume_gib = int(np.prod(shape0[1:])) * np.dtype(info0["dtype"]).itemsize / 1024**3
    print(f"volume {shape0[1]} x {shape0[2]} x {shape0[3]}, {np.prod(shape0[1:]) / 1e9:.2f} billion voxels")
    print(f"chunks {chunk_z} x {chunk_y} x {chunk_x}, {info0['n_levels']} pyramid levels")
    print(f"overview: level 1, z={z1} of {shape1[1] - 1}, {shape1[2]} x {shape1[3]}; region: level 0, z={z0}")
    print(f"full source {raw_volume_gib:.2f} GiB raw, requested window {patch.nbytes / 1024**2:.2f} MiB raw")


if __name__ == "__main__":
    main()
