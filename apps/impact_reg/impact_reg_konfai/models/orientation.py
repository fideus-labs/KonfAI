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

"""The images a feature network is run on, with their pixel axes in one order.

A network, MIND included, computes its channels along the pixel axes it is given: the same anatomy stored with
another axis order or sign (a NIfTI with diag(-1, -1, 1) beside a DICOM, a sagittal beside an axial acquisition) gives
other channels, and comparing fixed and moving channel by channel then compares different descriptors. Handing both
images over with their pixel axes in LPS order makes their features comparable. The registration result is physical,
so the caller samples it on the original fixed grid: nothing downstream changes.

ConvexAdam reads the moving image on the fixed grid, so both images already share their axes. It hands them over in LPS
order for a network trained on one orientation, and as they come for MIND, as its authors do (``reads_pixel_axes``).
"""

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from konfai.metric.measure.impact import model_key


def reads_pixel_axes(refs: Iterable[str]) -> bool:
    """Whether one of the models ``refs`` answers otherwise along other pixel axes, two images on one grid compared: a
    network does, while MIND's channels only change places, alike in both images."""
    return any(Path(model_key(ref)).parent.name != "MIND" for ref in refs)


def world_aligned(image: sitk.Image) -> sitk.Image:
    """``image`` with its pixel axes permuted and flipped into LPS order, the same pixels and physical content.

    Nothing is resampled. An oblique direction keeps the residual rotation of under 45 degrees, which the engines
    sample physically: resampling it onto world axes would pad the image by up to a third with filler that the
    metric then samples as content.
    """
    dimension = image.GetDimension()
    if np.allclose(np.array(image.GetDirection()).reshape(dimension, dimension), np.eye(dimension), atol=1e-6):
        return image
    return _oriented(image, "LPS")


def as_it_came(field: sitk.Image, image: sitk.Image) -> sitk.Image:
    """``field``, found on ``image`` in LPS order (:func:`world_aligned`), on ``image`` as it came: the same vectors, each
    at its pixel."""
    header = sitk.JoinSeries([image], 0.0, 1.0) if image.GetDimension() == 2 else image
    return _oriented(field, sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(header.GetDirection()))


def _oriented(image: sitk.Image, order: str) -> sitk.Image:
    if image.GetDimension() == 2:  # DICOMOrient takes volumes alone
        return sitk.DICOMOrient(sitk.JoinSeries([image], 0.0, 1.0), order)[:, :, 0]
    return sitk.DICOMOrient(image, order)


def world_aligned_pair(
    fixed: sitk.Image, moving: sitk.Image, fixed_mask: sitk.Image | None, moving_mask: sitk.Image | None
) -> tuple[sitk.Image, sitk.Image, sitk.Image | None, sitk.Image | None]:
    """``fixed``, ``moving`` and their masks through :func:`world_aligned`."""
    return tuple(None if image is None else world_aligned(image) for image in (fixed, moving, fixed_mask, moving_mask))
