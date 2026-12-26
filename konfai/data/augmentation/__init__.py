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


"""Data augmentation: draws applied per case copy, each a chain stage past the Expand marker."""

from konfai.data.augmentation.base import DataAugmentation as DataAugmentation
from konfai.data.augmentation.base import DataAugmentationsList as DataAugmentationsList
from konfai.data.augmentation.base import Foreign as Foreign
from konfai.data.augmentation.base import Prob as Prob
from konfai.data.augmentation.color import HUE as HUE
from konfai.data.augmentation.color import Brightness as Brightness
from konfai.data.augmentation.color import ColorTransform as ColorTransform
from konfai.data.augmentation.color import Contrast as Contrast
from konfai.data.augmentation.color import LumaFlip as LumaFlip
from konfai.data.augmentation.color import Saturation as Saturation
from konfai.data.augmentation.intensity import ContrastAroundMean as ContrastAroundMean
from konfai.data.augmentation.intensity import Gamma as Gamma
from konfai.data.augmentation.intensity import GaussianBlur as GaussianBlur
from konfai.data.augmentation.intensity import GaussianNoise as GaussianNoise
from konfai.data.augmentation.intensity import SimulateLowResolution as SimulateLowResolution
from konfai.data.augmentation.placed import CutOUT as CutOUT
from konfai.data.augmentation.placed import Noise as Noise
from konfai.data.augmentation.placed import PlacedDraw as PlacedDraw
from konfai.data.augmentation.placed import PlacedMask as PlacedMask
from konfai.data.augmentation.spatial import Elastix as Elastix
from konfai.data.augmentation.spatial import EulerTransform as EulerTransform
from konfai.data.augmentation.spatial import Flip as Flip
from konfai.data.augmentation.spatial import Permute as Permute
from konfai.data.augmentation.spatial import Rotate as Rotate
from konfai.data.augmentation.spatial import Scale as Scale
from konfai.data.augmentation.spatial import Translate as Translate

__all__ = [
    "HUE",
    "Brightness",
    "ColorTransform",
    "Contrast",
    "ContrastAroundMean",
    "CutOUT",
    "DataAugmentation",
    "DataAugmentationsList",
    "Elastix",
    "EulerTransform",
    "Flip",
    "Foreign",
    "Gamma",
    "GaussianBlur",
    "GaussianNoise",
    "LumaFlip",
    "Noise",
    "Permute",
    "PlacedDraw",
    "PlacedMask",
    "Prob",
    "Rotate",
    "Saturation",
    "Scale",
    "SimulateLowResolution",
    "Translate",
]
