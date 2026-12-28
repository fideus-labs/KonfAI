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

"""What the engines share: the graph module that runs one on a batch in pixel units, the winsorized intensities they
read, the translation between two subjects' centers of mass, and whether a mask restricts an image."""

import contextlib
import inspect
import os
import tempfile
from typing import TYPE_CHECKING

import numpy as np
import SimpleITK as sitk
import torch
from konfai.metric.measure.impact import no_texpr_fuser
from konfai.network import network
from konfai.network.external import ExternalTool
from konfai.utils.dataset import (
    AFFINE_ATTRIBUTE,
    DISPLACEMENT_FIELD_ATTRIBUTE,
    TRANSFORM_FILE_ATTRIBUTE,
    Attribute,
    affine_to_attribute,
    as_affine,
    image_to_data,
)
from konfai.utils.dataset.attribute import _flatten_transforms
from konfai.utils.errors import ConfigError

if TYPE_CHECKING:
    from ..native import PlaneFrame

#: The forms a preset declares its transform written in: the one the engine found ('native': an affine for linear maps,
#: elastix's rigid then B-spline as such, a field for what is dense), or its displacement on the fixed grid. A mean
#: (TTA, an ensemble) or a tiled run writes the field whatever the form.
TRANSFORM_TYPES = ("native", "field")


def check_transform_type(transform_type: str) -> None:
    if transform_type not in TRANSFORM_TYPES:
        raise ValueError(f"Unknown transform_type '{transform_type}': {' or '.join(map(repr, TRANSFORM_TYPES))}.")


def field_on(grid: sitk.Image, transform: sitk.Transform) -> sitk.Image:
    """``transform`` sampled as a float32 displacement field on ``grid``."""
    return sitk.TransformToDisplacementField(
        transform, sitk.sitkVectorFloat32, grid.GetSize(), grid.GetOrigin(), grid.GetSpacing(), grid.GetDirection()
    )


def displacement_on(grid: sitk.Image, transform: sitk.Transform) -> np.ndarray:
    """``field_on`` as an array, channel-first."""
    return image_to_data(field_on(grid, transform))[0]


def world_transform(transform: sitk.Transform, voxel: float) -> sitk.Transform:
    """``transform``, found in pixel units, in millimeters: ``voxel * T(p / voxel)``. A linear leaf keeps its matrix
    and scales its translation; a B-spline scales its control grid and its coefficients. Any other leaf raises."""
    world: list[sitk.Transform] = []
    for leaf in _flatten_transforms(transform.Downcast()):
        if leaf.IsLinear():
            affine = as_affine(leaf)
            affine.SetTranslation([value * voxel for value in affine.GetTranslation()])
            world.append(affine)
        elif isinstance(leaf, sitk.BSplineTransform):
            coefficients = []
            for image in leaf.GetCoefficientImages():
                scaled = image * voxel
                scaled.SetOrigin([value * voxel for value in image.GetOrigin()])
                scaled.SetSpacing([value * voxel for value in image.GetSpacing()])
                coefficients.append(scaled)
            world.append(sitk.BSplineTransform(coefficients, leaf.GetOrder()))
        else:
            raise ValueError(f"A {leaf.GetName()} has no native form here: it is written as its field.")
    return world[0] if len(world) == 1 else sitk.CompositeTransform(world)


def _native_file(transform: sitk.Transform, voxel: float) -> str | None:
    """``transform`` in millimeters in a transform file the output writes in place of its field, or None when it has
    no native form (its field is written)."""
    try:
        world = world_transform(transform, voxel)
    except ValueError:
        return None
    handle, path = tempfile.mkstemp(prefix="konfai_native_", suffix=".h5")
    os.close(handle)
    sitk.WriteTransform(world, path)
    return path


def _world_affine(linear: sitk.Transform, voxel: float, plane: "tuple[PlaneFrame, float] | None") -> np.ndarray:
    """``linear``, found in pixel units, as ``AFFINE_ATTRIBUTE`` records it, in millimeters. A plane's transform, found
    in its ``PlaneFrame``, is lifted as its field is: the plane's map, the identity along its normal, and along it the
    gap from one plane to the other."""
    matrix = affine_to_attribute(linear).reshape(linear.GetDimension(), -1)
    matrix[:, -1] *= voxel
    if plane is not None:
        frame, gap = plane
        axes, normal = frame.axes, frame.normal
        lifted = axes @ matrix[:, :2] @ axes.T + np.outer(normal, normal)
        matrix = np.column_stack([lifted, axes @ matrix[:, 2] + gap * normal])
    return matrix.ravel()


class EngineRegistration(ExternalTool):
    """Graph module: the fixed, moving and mask tensors with their geometry -> each sample's displacement field on the
    fixed grid, from ``engine.register``: KonfAI's ``ExternalTool`` with IMPACT-Reg's engines' call. A whole-image mask
    (the default) restricts nothing; each engine reads it as such.

    The engine measures lengths in the fixed image's finest pixel, and its field is brought back to millimeters: every
    length a preset sets (a step, a grid, a smoothing, a feature model's pixel) is a number of pixels, so a step of 1.2
    is 1.2 mm on 1 mm pixels and 1.2 um on 1 um pixels.

    An engine that found a linear transform (``transform_type: native``) returns it itself. The field KonfAI
    carries is that transform sampled, and the output's header records the map (``AFFINE_ATTRIBUTE``), which the
    output dataset writes in place of the field."""

    def __init__(self, engine, fuse_texpr: bool = True) -> None:
        super().__init__(engine)
        self._fuse_texpr = fuse_texpr

    def forward(self, *tensors: torch.Tensor, attributes: list[list[Attribute]]) -> torch.Tensor:
        # A 2-D image comes as a volume one plane thick (``plane.py``), and a tile of it without its z axis, which
        # KonfAI drops from a patch one plane thick and adds back to what comes out: ``call`` registers the plane.
        return super().forward(*(t if t.ndim == 5 else t.unsqueeze(2) for t in tensors), attributes=attributes)

    def call(self, images: list[sitk.Image | None], device_index: int, header: Attribute) -> np.ndarray:
        flat = images[0].GetSize()[2] == 1
        if flat:  # every plane in the fixed one's frame (``PlaneFrame``), lifted back through it
            from ..native import PlaneFrame, PlaneHeader

            frame = PlaneFrame.of(images[0].GetDirection(), 0)
            gap = frame.gap(images[0].GetOrigin(), images[1].GetOrigin())
            planes = []
            for image in images:
                seen, plane = PlaneHeader(image, 0, frame), image[:, :, 0]
                plane.SetOrigin(seen.GetOrigin())
                plane.SetDirection(seen.GetDirection())
                planes.append(plane)
            images = planes
        voxel = min(images[0].GetSpacing())
        for image in images:  # the same pixels, measured in the fixed image's finest pixel
            image.SetSpacing([v / voxel for v in image.GetSpacing()])
            image.SetOrigin([v / voxel for v in image.GetOrigin()])
        fixed, moving, fixed_mask, moving_mask = images
        with contextlib.nullcontext() if self._fuse_texpr else no_texpr_fuser():
            result = self._engine.register(fixed, moving, device_index, fixed_mask, moving_mask)
        transform = result if isinstance(result, sitk.Transform) else None
        field = result if transform is None else displacement_on(fixed, transform)
        field *= voxel
        if flat:  # the plane's displacement through its frame, and along its normal from one plane to the other
            field = np.moveaxis(frame.lift(np.moveaxis(field, 0, -1).astype(np.float64), gap), -1, 0).astype(
                field.dtype
            )
        # The output's header is the fixed image's: an ':omezarr' output dataset then writes an RFC-5 field.
        header[DISPLACEMENT_FIELD_ATTRIBUTE] = "true"
        if transform is not None and transform.IsLinear():
            header[AFFINE_ATTRIBUTE] = _world_affine(transform, voxel, (frame, gap) if flat else None)
        elif transform is not None and not flat and (native := _native_file(transform, voxel)) is not None:
            header[TRANSFORM_FILE_ATTRIBUTE] = native  # a plane's B-spline is written as its field
        return field


class PairRegistration(network.Network):
    """The graph every registration engine runs in: the pair and its masks (branches 0 to 3) through ``engine``, then
    ``DisplacementField``, the output module the presets name."""

    #: Its output is a displacement field in world units: KonfAI blends it in float32, not float16.
    full_precision_outputs = True

    def __init__(
        self,
        engine,
        optimizer: network.OptimizerLoader,
        schedulers: dict[str, network.LRSchedulersLoader],
        outputs_criterions: dict[str, network.TargetCriterionsLoader],
        fuse_texpr: bool = True,
    ) -> None:
        super().__init__(
            in_channels=1, optimizer=optimizer, schedulers=schedulers, outputs_criterions=outputs_criterions, dim=3
        )
        registration = EngineRegistration(engine, fuse_texpr)
        self.add_module("Registration", registration, in_branch=[0, 1, 2, 3], out_branch=["registration"])
        self.add_module("DisplacementField", torch.nn.Identity(), in_branch=["registration"], out_branch=["dvf"])


def winsorized(image: sitk.Image, low: float = 0.01, high: float = 99.99) -> sitk.Image:
    """``image`` clamped to its ``low`` and ``high`` percentiles: mutual information, an Otsu threshold and MIND all
    read the image's range, which a few lone extreme pixels would otherwise set. The default is not ANTs' 0.5-99.5:
    over the whole volume, air included, that clamps the tissues of a CBCT into one value."""
    bottom, top = np.percentile(sitk.GetArrayViewFromImage(image), (low, high))
    if top <= bottom:
        return image  # background almost everywhere (a tile past the tissue): clamped, it would be constant
    return sitk.Clamp(image, image.GetPixelID(), float(bottom), float(top))


def center_of_mass_translation(
    fixed: sitk.Image,
    moving: sitk.Image,
    fixed_mask: sitk.Image | None = None,
    moving_mask: sitk.Image | None = None,
    kind: str = "com",
) -> list[float]:
    """The translation from ``fixed``'s center of mass to ``moving``'s: where a linear stage starts for a preset that
    declares ``moments_init: com`` (with ``kind='cof'``, from the center of one frame to the other's).

    Each center is taken in its image's own physical space, inside its mask if it has one, on intensities winsorized
    to their 0.5-99.5 percentiles and counted from the lower one. Raw, a background outweighs a sparse subject (the
    36 um between an organoid's two rounds come out as 11), CT clipped at 0 weighs bone tens of times over soft tissue,
    and a stray bright pixel weighs more than whole organs. Only the centroid is used: a near-symmetric subject has
    ambiguous principal axes. It is ``native.mapped_centre``, the one the out-of-core route takes on the twins, so that
    both start from the same translation to the bit.
    """
    from ..native import Mapped, geometry_of, mapped_centre

    def centre(image: sitk.Image, mask: sitk.Image | None) -> np.ndarray:
        image = sitk.Cast(image, sitk.sitkFloat32)
        region = None
        if mask is not None:
            # On the image's grid (a mask may come on another): onto the same grid, the resample is a copy.
            identity = sitk.Transform(image.GetDimension(), sitk.sitkIdentity)
            mask = sitk.Resample(sitk.Cast(mask != 0, sitk.sitkUInt8), image, identity, sitk.sitkNearestNeighbor)
            region = Mapped(sitk.GetArrayViewFromImage(mask), geometry_of(mask))
        return mapped_centre(Mapped(sitk.GetArrayViewFromImage(image), geometry_of(image)), region, kind)

    return (centre(moving, moving_mask) - centre(fixed, fixed_mask)).tolist()


def is_partial_mask(mask: sitk.Image | None) -> bool:
    """Whether ``mask`` restricts the region: some pixels in (not 0), some out. konfai-apps fills an absent mask with
    ones, which restricts nothing."""
    if mask is None:
        return False
    array = sitk.GetArrayViewFromImage(mask)
    return bool((array != 0).any()) and bool((array == 0).any())


def engine_of(config: dict, network_class: type, level_class: type):
    """The engine a prediction config describes, built as the config binder builds ``network_class`` (a backend's
    ``RegistrationNet``, its levels ``level_class``): for the out-of-core run, which drives the engine itself rather
    than through a KonfAI prediction."""
    from konfai_apps.app_repository import LocalAppRepository

    from .impact_loss import ModelSpec

    def specs(models: dict | None) -> dict:
        return {name: ModelSpec(**spec) for name, spec in (models or {}).items()}

    block = dict(LocalAppRepository._model_param_block(config)[1])
    for key in ("optimizer", "schedulers", "outputs_criterions"):
        block.pop(key, None)
    unknown = sorted(set(block) - set(inspect.signature(network_class).parameters))
    if unknown:  # a key of an earlier release, which the constructor would refuse as an unexpected keyword
        raise ConfigError(
            f"The preset's model block sets {', '.join(unknown)}, which {network_class.__name__} does not take.",
            "Remove it from the model block: no release since reads it.",
        )
    block["models"] = specs(block.get("models"))
    block["levels"] = {
        name: level_class(**{**level, "models": specs(level.get("models"))})
        for name, level in (block.get("levels") or {}).items()
    }
    return network_class(**block).get_submodule("Registration")._engine
