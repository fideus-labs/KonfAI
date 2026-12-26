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

"""grow.py SOURCE OUT AXES|padN: SOURCE (an image file) grown twice
along each numpy axis in AXES (0 = the stored slices, 1 and 2 = the plane; "s" = the one along the body's long axis,
which KonfAI sweeps after Canonical, whatever the direction): the volume and its mirror end to end, same spacing,
origin and direction, written to OUT. AXES "padN" (or "pads"): slices of air along N instead of the mirror."""

import sys

import numpy as np
import SimpleITK as sitk
import torch
from konfai.data.geometry import nearest_remap
from konfai.data.transform.shape import Canonical

source, out, how = sys.argv[1], sys.argv[2], sys.argv[3]
pad = how.startswith("pad")  # padN: the volume and as many slices of its minimum (air) along N, no second anatomy
image = sitk.ReadImage(source)
direction = torch.tensor(image.GetDirection(), dtype=torch.double).reshape(3, 3)
# the input axis Canonical reads into its first array axis (S), by its own choice, an oblique case's too
long_axis = nearest_remap(direction.inverse() @ Canonical().canonical_direction)[0][0]
axes = [long_axis if a == "s" else int(a) for a in ([how[3:]] if pad else how.split(","))]
array = sitk.GetArrayFromImage(image)
for axis in axes:
    array = np.concatenate([array, np.full_like(array, array.min()) if pad else np.flip(array, axis)], axis)
grown = sitk.GetImageFromArray(array, isVector=image.GetNumberOfComponentsPerPixel() > 1)
grown.SetSpacing(image.GetSpacing())
grown.SetOrigin(image.GetOrigin())
grown.SetDirection(image.GetDirection())
sitk.WriteImage(grown, out)
assert grown.GetSize()[2 - axes[0]] == 2 * image.GetSize()[2 - axes[0]]
print(out, "axes", axes, image.GetSize(), "->", grown.GetSize(), image.GetSpacing(), image.GetPixelIDTypeAsString())
