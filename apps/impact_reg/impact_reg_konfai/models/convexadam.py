# Copyright (c) 2025-2026 Valentin Boussot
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

"""ConvexAdam (itk-impact) registration as a self-contained KonfAI model.

Same idiomatic ``add_module`` graph and the same output contract as the elastix preset
(``DisplacementField`` on the FIXED grid),
so the orchestrator / app.json / ensemble / uncertainty are unchanged. The engine here is
the native, in-memory itk-impact ConvexAdam pipeline (``pip install itk-impact``) instead of
the elastix binary:

    ImpactCoarseRegistration                   [coupled-convex init, IMPACT features]
      -> ImpactFineRegistration                [Adam instance optimization, IMPACT features]

The IMPACT feature models (e.g. MIND) are TorchScript ``.pt`` files fetched from Hugging Face
and wrapped as ``itk.ImpactModelConfiguration``: the same models the elastix and FireANTs presets use, compared by
the IMPACT loss every engine shares (``impact_loss.py``: models, distances, normalization, Static and Jacobian),
which needs itk-impact 0.1.6 or later.

NOTE: do NOT add ``from __future__ import annotations``: KonfAI's config engine relies on
runtime-evaluated annotations (``get_origin``); PEP 563 stringized annotations break binding.
"""

import json
import math
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Annotated, Literal

import itk
import numpy as np
import SimpleITK as sitk
import torch
import tqdm
from konfai.network import network
from konfai.utils.config import Config, Range
from konfai.utils.dataset import image_to_data
from konfai.utils.errors import ConfigError, MeasureError

from .impact_loss import (
    FeatureMapUpdateInterval,
    LevelSpec,
    LNCCKernel,
    MixedPrecision,
    Mode,
    ModelSpec,
    Normalize,
    check_models,
    drawn_patches,
    feature_model,
    layer_weights,
    level_models,
    per_kept_layer,
    plane_model,
    sorted_specs,
)
from .intensity import PairRegistration, center_of_mass_translation, is_partial_mask
from .orientation import reads_pixel_axes, world_aligned_pair

DIM = 3


# A UI reads the tuning knobs straight from the TYPES on ``RegistrationNet.__init__`` and ``ModelSpec``:
# ``Annotated[.., Range]`` gives numeric spin bounds; ``Literal`` / ``Annotated[str, Choices]`` a dropdown.
# ``models`` is a dict-of-objects (one ``ModelSpec`` per feature model): the same shape as the elastix presets,
# so SlicerKonfAI renders each model as a repeatable block with a ``ref`` / ``distance`` combo box.
def _image_f(dimension: int):
    return itk.Image[itk.F, dimension]


#: Bytes of the dense field an ITK streaming writer asks for at once (a slab of whole planes, one at least).
_SLAB_BYTES = 64 << 20


def _engine_class(name: str, suffix: str = "") -> type:
    """The itk-impact class ``name``, from the module that wraps it: ``itk.<name>`` first loads every ITK module
    itk-impact depends on, some 16 s, and a registration calls none of them."""
    return getattr(import_module(f"itk.itk{name}Python"), f"itk{name}{suffix}")


def _coarse_registration_type(dimension: int = DIM):
    """The coupled-convex initializer (itk-impact's ImpactCoarseRegistration)."""
    return _engine_class("ImpactCoarseRegistration", f"IF{dimension}IF{dimension}")


def _fine_registration_type(dimension: int = DIM):
    """The Adam instance-optimization stage (itk-impact's ImpactFineRegistration)."""
    return _engine_class("ImpactFineRegistration", f"IF{dimension}IF{dimension}")


def _sitk_to_itk(image: sitk.Image, pixel: type = np.float32) -> "itk.Image":
    """Copy a scalar SimpleITK image (with its geometry) into an ``itk.Image[F, dimension]`` (``itk.Image[UC,
    dimension]`` for ``np.uint8``)."""
    dimension = image.GetDimension()
    itk_image = itk.image_from_array(sitk.GetArrayFromImage(image).astype(pixel))
    itk_image.SetOrigin([float(v) for v in image.GetOrigin()])
    itk_image.SetSpacing([float(v) for v in image.GetSpacing()])
    itk_image.SetDirection(
        itk.matrix_from_array(np.asarray(image.GetDirection(), dtype=float).reshape(dimension, dimension))
    )
    return itk_image


def _binary_mask(mask: sitk.Image, image: sitk.Image) -> sitk.Image:
    """``mask`` as 0/1 (in where not 0) on ``image``'s grid. A mask on that grid can differ from it by float rounding
    once it has crossed KonfAI's Attribute round-trip, and itk-impact would then resample it: it takes the image's
    header, so that every change of grid moves it as it moves the image. A mask on another grid is resampled onto it
    by nearest neighbor, as elastix reads a mask in physical space."""
    binary = mask != 0
    if binary.GetSize() == image.GetSize() and all(
        np.allclose(getattr(binary, query)(), getattr(image, query)(), atol=1e-4)
        for query in ("GetOrigin", "GetSpacing", "GetDirection")
    ):
        binary.CopyInformation(image)
        return binary
    return sitk.Resample(binary, image, sitk.Transform(), sitk.sitkNearestNeighbor, 0)


def _translated(image: sitk.Image, shift: np.ndarray) -> sitk.Image:
    """``image`` placed ``shift`` (physical) back: ``translated(p) = image(p + shift)``, its pixels as they are."""
    moved = sitk.Image(image)
    moved.SetOrigin([float(v) for v in np.subtract(image.GetOrigin(), shift)])
    return moved


def _itk_impact_predates_its_stages() -> bool:
    """Whether the itk-impact imported is older than 0.1.6, the first whose stages take what this module sets, read
    off its symbols: 0.1.5 has ``ImpactModelConfiguration`` already and no ``SetSamplingPercentage``. A source build
    carries no distribution to read a version from, and a distribution may name another install than the one
    imported."""
    try:
        return not hasattr(_fine_registration_type(DIM).New(), "SetSamplingPercentage")
    except (ImportError, AttributeError):
        return True


#: The keys of the affine pre-alignment ConvexAdam ran before ``moments_init``: refused by name, never bound.
_LINEAR_KEYS = ("linear", "linear_iterations", "linear_sampling")


def refuse_linear_keys(block) -> None:
    """Refuse a model block that still sets ConvexAdam's former affine pre-alignment: read as unknown keys, the preset
    would register without it a pair it used to bring within the coarse search."""
    given = [key for key in _LINEAR_KEYS if key in block]
    if given:
        raise ConfigError(
            f"ConvexAdam has no affine pre-alignment any more ({', '.join(given)}): the stages read the pair as it"
            " comes.",
            "Remove them. For a pair the coarse search does not reach, moments_init: com (the centres of mass) or cof"
            " (the frames' centres) starts it from the translation between the centres.",
        )


def _itk_field_to_sitk_transform(field: "itk.Image", reference: sitk.Image) -> sitk.Transform:
    """Wrap an itk displacement field (on the fixed grid) as a SimpleITK ``DisplacementFieldTransform``, which
    only takes a float64 field."""
    sitk_field = sitk.GetImageFromArray(itk.array_view_from_image(field).astype(np.float64), isVector=True)
    sitk_field.CopyInformation(reference)
    return sitk.DisplacementFieldTransform(sitk_field)


class ConvexAdamEngine:
    """Register a fixed/moving pair with the itk-impact ConvexAdam pipeline; return the displacement field on the fixed grid.

    The IMPACT feature models are fetched and probed once, by KonfAI (``repo:filename`` on Hugging Face), and reused
    across cases.
    Masks restrict the stages' similarity to where they are not 0, as in the FireANTs engine, unless
    deformable_masked is off; a fixed mask with no pixel in it (a tile the tissue does not reach) gives a zero field when
    the stages read the masks, and is ignored with the image when they do not.
    """

    def __init__(
        self,
        stage_models: dict[str, list[ModelSpec]],
        mixed_precision: bool,
        grid_spacing: int,
        displacement_half_width: int,
        iterations: int,
        learning_rate: float,
        regularization_weight: float,
        grid_shrink: int,
        control_grid_smoothing: int,
        stages: list[str],
        seed: int,
        mode: str = "Static",
        normalize: bool = True,
        feature_map_update_interval: int = -1,
        lncc_kernel: int = 5,
        voxel_sampling: float = 1.0,
        balance_coarse_layers: bool = False,
        deformable_masked: bool = True,
        moments_init: str = "none",
    ) -> None:
        # Checked here, before any download: past this point a bad value fails at the first case, or not at all.
        if stages and _itk_impact_predates_its_stages():
            raise MeasureError(
                "The ConvexAdam stages need itk-impact 0.1.6 or later.",
                "Install the itk-impact the preset's requirements.txt names, beside the torch its wheels are built"
                " against.",
            )
        if any(stage not in ("coarse", "fine") for stage in stages) or "coarse" in stages[1:]:
            # The coarse stage starts from scratch: after a 'fine' it would throw the refinement away.
            raise ValueError(
                f"stages {stages} is not a ConvexAdam chain: 'coarse' (first, once) then 'fine', e.g. "
                "['coarse', 'fine']."
            )
        if not stages:
            raise ValueError("stages=[] leaves nothing to register.")
        for stage in stages:
            # Without a model both itk-impact filters compare raw intensities (SSD, then MSE), a different method
            # from the one the preset describes.
            check_models(stage_models.get(stage, []), f"ConvexAdam {stage} stage", dense=True)
            for spec in stage_models[stage]:
                if spec.voxel_size is not None and len(spec.voxel_size) != DIM:
                    raise ValueError(
                        f"ConvexAdam: model '{spec.ref}' has voxel_size {spec.voxel_size}; give {DIM} "
                        "values, or leave it out for the image as it is."
                    )
        for name, value, low in (
            ("grid_spacing", grid_spacing, 1),
            ("displacement_half_width", displacement_half_width, 1),
            ("grid_shrink", grid_shrink, 1),
            ("iterations", iterations, 0),
            ("control_grid_smoothing", control_grid_smoothing, 0),
        ):
            if value < low:
                # itk-impact takes these unsigned and divides by the spacing and the shrink factor.
                raise ValueError(f"{name} must be at least {low}, got {value}.")
        if mode not in ("Static", "Jacobian"):
            raise ValueError(f"mode must be 'Static' or 'Jacobian', got '{mode}'.")
        if moments_init not in ("cof", "com", "none"):
            raise ValueError(f"moments_init must be 'cof', 'com' or 'none', got '{moments_init}'.")
        if lncc_kernel < 1 or lncc_kernel % 2 == 0:
            raise ValueError(f"lncc_kernel must be odd, got {lncc_kernel}: an even window has no centre voxel.")
        self._stages = stages
        self._stage_models = {stage: stage_models[stage] for stage in stages}
        # Each model fetched and shaped by the registry. The fine stage in Jacobian mode differentiates the metric
        # through its networks: probed at the first run, so a layer without a gradient is refused there.
        self._feature_models = {
            stage: [feature_model(spec) for spec in specs] for stage, specs in self._stage_models.items()
        }
        self._unchecked = self._feature_models["fine"] if mode == "Jacobian" and "fine" in stages else []
        # The patch each model runs on: the whole image (0), or, sampled in Jacobian mode, the receptive field around
        # every drawn point, as elastix's metric does (itk-impact's PatchSize).
        self._patches = {stage: [0] * len(specs) for stage, specs in self._stage_models.items()}
        # Built lazily and cached per stage: constructing a model configuration loads the TorchScript model from disk
        # in C++, so each stage's list is built once and reused for every case.
        self._configurations: dict[tuple[str, int], list] = {}
        self._mixed_precision = mixed_precision
        self._grid_spacing = grid_spacing
        self._displacement_half_width = displacement_half_width
        self._iterations = iterations
        self._learning_rate = learning_rate
        self._regularization_weight = regularization_weight
        self._grid_shrink = grid_shrink
        self._control_grid_smoothing = control_grid_smoothing
        self._seed = seed
        self._mode = mode
        self._normalize = normalize
        self._feature_map_update_interval = feature_map_update_interval
        self._lncc_kernel = lncc_kernel
        self._balance_coarse_layers = balance_coarse_layers
        self._deformable_masked = deformable_masked
        self._moments_init = moments_init
        self._draw(voxel_sampling)

    def _draw(self, share: float) -> None:
        """The fine stage's similarity reads ``share`` of its points at every iteration, drawn anew at each one, and
        every cell of the control grid steps: in Jacobian mode each model then runs on the patch of its receptive field
        around every drawn point, as elastix's metric does."""
        if not 0 < share <= 1:
            raise ValueError(f"voxel_sampling is a share of the voxels, in (0, 1]: got {share}.")
        if "fine" not in self._stages:
            self._voxel_sampling = share
            return
        patches = [0] * len(self._stage_models["fine"])
        if share < 1:  # itk-impact refuses an LNCC too, but only once the case has been read and the models loaded
            patches = self._drawn_patches() or patches
        if patches != self._patches["fine"]:  # the configurations built on the former patches go
            self._patches["fine"] = patches
            self._configurations = {key: value for key, value in self._configurations.items() if key[0] != "fine"}
        self._voxel_sampling = share

    def _points(self, size: Sequence[int], held: int | None = None) -> int:
        """The points the fine stage's similarity draws among: ``held``, those of a fixed mask it reads, else the
        cells of the control grid in Static mode (it reads the pooled maps) and the pixels in Jacobian mode."""
        return held or (control_cells(size, self._grid_shrink) if self._mode == "Static" else math.prod(size))

    def _drawn_patches(self) -> list[int]:
        return drawn_patches(
            self._stage_models["fine"], self._feature_models["fine"], self._mode, "ConvexAdam fine stage"
        )

    def check_sampled(self, sizes: Sequence[Sequence[int]], samples: int) -> None:
        """Refuse what a draw of ``samples`` points an iteration cannot score (an LNCC, a model with no receptive
        field) from the pixel shapes of the fixed images the fine stage reads whole, before anything is read. A fixed
        mask it reads holds fewer points, counted once read, where ``refine_by_regions`` refuses: its case is not in
        ``sizes``."""
        if "fine" in self._stages and samples < max(map(self._points, sizes), default=0):
            self._drawn_patches()

    def check_gradients(self) -> None:
        """Probe the fine stage's networks once for a gradient through every weighted layer, which Jacobian mode
        differentiates the metric through: before any compute, as the other engines refuse a layer without one."""
        for model in self._unchecked:
            model.check(gradient=True)
        self._unchecked = []

    def _model_configurations(self, stage: str, dimension: int) -> list:
        """One model configuration per feature model of ``stage``, built once and reused across cases.

        Constructing one loads the TorchScript module from disk on the C++ side; the coarse and fine filters copy
        each configuration by value in ``AddModelConfiguration``, the copy sharing the loaded module. A model
        without voxel_size gets 0 there, which itk-impact reads as the image as it is. Its patch is the whole image
        (0), or, in the sampled Jacobian mode of the fine stage, its receptive field. A 2-D image takes a 3-D model's
        2-D version, and the first values of its voxel_size.
        """
        if (stage, dimension) not in self._configurations:
            configurations = []
            for spec, model, patch in zip(
                self._stage_models[stage], self._feature_models[stage], self._patches[stage], strict=True
            ):
                if model.dim > dimension:
                    model = feature_model(plane_model(spec))
                    model.dim = dimension  # its 2-D version, which a local file's absent registry entry calls 3-D
                # Patch size 0 is the whole image in one piece: the overlap only places and blends patches.
                voxel = ([float(v) for v in spec.voxel_size[:dimension]] if spec.voxel_size is not None else None) or [
                    0.0
                ] * dimension
                configuration = _engine_class("ImpactModelConfiguration")(
                    model.model_path,
                    model.dim,
                    model.in_channels,
                    [patch] * model.dim,
                    voxel,
                    [0] * model.dim,
                    [bit == "1" for bit in spec.layers_mask],
                    self._mixed_precision,
                )
                configuration.SetFeatureNormalization(spec.feature_normalization)
                configurations.append(configuration)
            self._configurations[stage, dimension] = configurations
        return self._configurations[stage, dimension]

    @staticmethod
    def _restrict(stage, fixed_mask: "itk.Image | None", moving_mask: "itk.Image | None") -> None:
        """Hand ``stage`` the masks there are, each on its image's grid: without one, the filter runs unmasked."""
        if fixed_mask is not None:
            stage.SetFixedMask(fixed_mask)
        if moving_mask is not None:
            stage.SetMovingMask(moving_mask)

    def _new_coarse(self, fixed, moving, fixed_mask, moving_mask, device: str):
        """The coarse stage's filter, set as the engine says (both routes run it)."""
        dimension = fixed.GetImageDimension()
        coarse = _coarse_registration_type(dimension).New()
        coarse.SetFixedImage(fixed)
        coarse.SetMovingImage(moving)
        self._restrict(coarse, fixed_mask, moving_mask)
        specs = self._stage_models["coarse"]
        for configuration in self._model_configurations("coarse", dimension):
            coarse.AddModelConfiguration(configuration)
        # Each layer's distance, the weights, the PCA and the channel subset reach it as they reach the fine stage; the
        # coarse stage takes a distance over each cell's window (NCC and LNCC alike, lncc_kernel being the fine stage's).
        coarse.SetDistance(per_kept_layer(specs, lambda spec: spec.distance))
        coarse.SetLayersWeight(layer_weights(specs))
        coarse.SetPCA(per_kept_layer(specs, lambda spec: int(spec.pca)))
        coarse.SetSubsetFeatures(per_kept_layer(specs, lambda spec: int(spec.subset_features)))
        # The coarse cost is never divided by its value at zero displacement: the coupling schedule's coefficients are
        # absolute. It stays raw, its layers weighed by layers_weight, or, with balance_coarse_layers, by their spread
        # over the candidates, their total spread the raw one; `normalize` is the fine stage's.
        coarse.SetNormalizeLosses(False)
        coarse.SetBalanceLosses(self._balance_coarse_layers)
        coarse.SetGridSpacing(self._grid_spacing)
        coarse.SetDisplacementHalfWidth(self._displacement_half_width)
        coarse.SetDevice(device)
        coarse.SetSeed(self._seed)
        return coarse

    def _coarse(
        self,
        fixed: "itk.Image",
        moving: "itk.Image",
        fixed_mask: "itk.Image | None",
        moving_mask: "itk.Image | None",
        device: str,
    ) -> "itk.Image":
        """ConvexAdam coarse coupled-convex initializer -> robust low-resolution field on the fixed grid."""
        coarse = self._new_coarse(fixed, moving, fixed_mask, moving_mask, device)
        coarse.Update()
        field = coarse.GetOutput()
        field.DisconnectPipeline()
        return field

    def _new_fine(self, fixed, moving, fixed_mask, moving_mask, device: str):
        """The fine stage's filter, set as the engine says, but for its start and its iterations (both routes run
        it)."""
        dimension = fixed.GetImageDimension()
        fine = _fine_registration_type(dimension).New()
        fine.SetFixedImage(fixed)
        fine.SetMovingImage(moving)
        self._restrict(fine, fixed_mask, moving_mask)
        specs = self._stage_models["fine"]
        for configuration in self._model_configurations("fine", dimension):
            fine.AddModelConfiguration(configuration)
        fine.SetDistance(per_kept_layer(specs, lambda spec: spec.distance))
        fine.SetLayersWeight(layer_weights(specs))
        fine.SetSubsetFeatures(per_kept_layer(specs, lambda spec: int(spec.subset_features)))
        fine.SetPCA(per_kept_layer(specs, lambda spec: int(spec.pca)))
        fine.SetNormalizeLosses(self._normalize)
        fine.SetMode(self._mode)
        fine.SetFeatureMapUpdateInterval(self._feature_map_update_interval)
        fine.SetLNCCKernel(self._lncc_kernel)
        fine.SetSamplingPercentage(self._voxel_sampling)
        # ConvexAdam returns the field its last iteration evaluates, before that iteration's step.
        fine.SetNumberOfIterations(max(self._iterations - 1, 0))
        fine.SetLearningRate(self._learning_rate)
        fine.SetRegularizationWeight(self._regularization_weight)
        fine.SetGridShrinkFactor(self._grid_shrink)
        fine.SetControlGridSmoothingIterations(self._control_grid_smoothing)
        fine.SetDevice(device)
        fine.SetSeed(self._seed)
        return fine

    def _fine(
        self,
        fixed: "itk.Image",
        moving: "itk.Image",
        fixed_mask: "itk.Image | None",
        moving_mask: "itk.Image | None",
        initial_field: "itk.Image | None",
        device: str,
    ) -> "itk.Image":
        """Adam instance-optimization refinement, warm-started from ``initial_field`` (zero if none)."""
        fine = self._new_fine(fixed, moving, fixed_mask, moving_mask, device)
        fine.SetInitialDisplacementField(initial_field if initial_field is not None else self._zero_field(fixed))

        # Optional terminal progress over the Adam iterations, driven from the metric trace. ``disable=None``
        # auto-hides it when stderr is not a TTY (e.g. under KonfAI/Slicer, where the outer "Prediction" bar
        # already reports progress), so captured logs stay clean; ``leave=False`` avoids stacking one bar per
        # patch. The observer is best-effort: if the filter emits no IterationEvent the bar just fills at the end.
        progress = tqdm.tqdm(total=self._iterations or None, desc="Registration", ncols=0, leave=False, disable=None)

        def _update(*_: object) -> None:
            values = list(fine.GetMetricValuesPerIteration())
            progress.n = min(len(values), self._iterations)
            if values:
                progress.set_description(f"Registration : iter {len(values)} | metric {float(values[-1]):.4f}")
            progress.refresh()

        try:
            fine.AddObserver(itk.IterationEvent(), _update)
        except Exception:  # nosec B110 - progress is best-effort; never fail a run over the bar
            pass
        try:
            fine.Update()
        finally:
            # The observer's closure holds ``fine`` and ``fine`` holds the observer: a cycle through C++ that
            # Python's collector cannot see.
            fine.RemoveAllObservers()
        progress.n = progress.total or self._iterations  # show completion even if no IterationEvent fired
        progress.refresh()
        progress.close()
        field = fine.GetDisplacementField()
        field.DisconnectPipeline()
        return field

    @staticmethod
    def _zero_field(reference: "itk.Image") -> "itk.Image":
        """An all-zero displacement field on ``reference``'s grid (identity warm-start for a lone fine stage)."""
        dimension = reference.GetImageDimension()
        field = itk.Image[itk.Vector[itk.F, dimension], dimension].New()
        field.CopyInformation(reference)
        field.SetRegions(reference.GetLargestPossibleRegion())
        field.Allocate()
        zero = itk.Vector[itk.F, dimension]()
        zero.Fill(0)  # itk::Vector default ctor does not zero-initialize
        field.FillBuffer(zero)
        return field

    def _run_stages(
        self,
        fixed: "itk.Image",
        moving: "itk.Image",
        fixed_mask: "itk.Image | None",
        moving_mask: "itk.Image | None",
        device: str,
    ) -> "itk.Image | None":
        """Run the configured coarse/fine chain; each fine warm-starts from the running field.

        ``coarse`` produces a field from scratch; ``fine`` refines the running field. So ``['coarse']`` is a
        coarse-only app, ``['fine']`` a fine-only app (zero warm-start), and ``['coarse', 'fine']`` chains both
        (the composite).
        """
        field: itk.Image | None = None
        for stage in self._stages:
            field = (
                self._coarse(fixed, moving, fixed_mask, moving_mask, device)
                if stage == "coarse"
                else self._fine(fixed, moving, fixed_mask, moving_mask, field, device)
            )
        return field

    def register(
        self,
        fixed: sitk.Image,
        moving: sitk.Image,
        device_index: int,
        fixed_mask: sitk.Image | None = None,
        moving_mask: sitk.Image | None = None,
    ) -> np.ndarray:
        """Register ``moving`` onto ``fixed``; return the displacement field, channel-first, on the fixed grid.

        ``fixed_mask`` and ``moving_mask`` (each on its image's grid, or resampled onto it by nearest neighbor)
        restrict the stages' similarity to where they are not 0, unless ``deformable_masked`` is off."""
        if not self._deformable_masked:  # no stage reads them: nothing to prepare
            fixed_mask = moving_mask = None
        if fixed_mask is not None and not sitk.GetArrayViewFromImage(fixed_mask).any():
            # A fixed mask with no pixel in it leaves nothing to register: a zero field, as the elastix engine
            # returns (in a tiled run, every tile the tissue does not reach).
            return np.zeros((fixed.GetDimension(), *fixed.GetSize()[::-1]), dtype=np.float32)
        # Only a mask that restricts (some pixels in, some out) reaches the filters, decided on the mask as given:
        # konfai-apps writes an all-ones default on the FIXED grid for both sides.
        fixed_mask = _binary_mask(fixed_mask, fixed) if is_partial_mask(fixed_mask) else None
        moving_mask = _binary_mask(moving_mask, moving) if is_partial_mask(moving_mask) else None
        if fixed_mask is not None and moving_mask is None:
            # As FireANTs gives the side without a mask a whole-image one: warped with the moving image, it drops the
            # fixed pixels the field sends out of it, as elastix does too.
            moving_mask = sitk.Image(moving.GetSize(), sitk.sitkUInt8) + 1
            moving_mask.CopyInformation(moving)
        # The starting translation, when asked for: the moving image and its mask placed by it (their origin moved,
        # nothing resampled), and the field it leaves added to the stages' field.
        shift = None
        if self._moments_init != "none":
            shift = np.asarray(
                center_of_mass_translation(fixed, moving, fixed_mask, moving_mask, kind=self._moments_init)
            )
            moving = _translated(moving, shift)
            moving_mask = None if moving_mask is None else _translated(moving_mask, shift)
        device = f"cuda:{device_index}" if device_index >= 0 else "cpu"
        self.check_gradients()
        # Feature networks compute their channels along the pixel axes they are given: for one, both images go in with
        # their pixel axes in LPS order, as in the elastix and FireANTs engines, each mask with its image. Nothing is
        # resampled, so the physical space and every transform stay the same, and the field is sampled on the fixed
        # image as it came. On MIND alone the pair goes in as it came: on a flipped axis whose size is no multiple of
        # the spacing, the cells would start from the other end and the field would leave ConvexAdam's.
        grid = fixed
        if reads_pixel_axes(spec.ref for specs in self._stage_models.values() for spec in specs):
            fixed, moving, fixed_mask, moving_mask = world_aligned_pair(fixed, moving, fixed_mask, moving_mask)
        reoriented = fixed is not grid
        # KonfAI sizes SimpleITK's thread pool to this rank's share of the cores (apply_cpu_thread_budget); ITK
        # Python keeps a pool of its own, which would take every core in every rank.
        itk.MultiThreaderBase.SetGlobalDefaultNumberOfThreads(sitk.ProcessObject.GetGlobalDefaultNumberOfThreads())
        # The stages read the images as they are, as ConvexAdam does.
        fixed_itk = _sitk_to_itk(fixed)
        moving_itk = _sitk_to_itk(moving)
        fixed_mask_itk = None if fixed_mask is None else _sitk_to_itk(fixed_mask, np.uint8)
        moving_mask_itk = None if moving_mask is None else _sitk_to_itk(moving_mask, np.uint8)
        # The coarse and fine filters bring the moving image and its mask onto the fixed grid themselves when the
        # grids differ, and their field is the answer.
        field = self._run_stages(fixed_itk, moving_itk, fixed_mask_itk, moving_mask_itk, device)
        if not reoriented:
            dvf = np.array(np.moveaxis(itk.array_view_from_image(field), -1, 0), order="C")
        else:
            aligned = _itk_field_to_sitk_transform(field, fixed)
            dvf = image_to_data(
                sitk.TransformToDisplacementField(
                    aligned,
                    sitk.sitkVectorFloat32,
                    grid.GetSize(),
                    grid.GetOrigin(),
                    grid.GetSpacing(),
                    grid.GetDirection(),
                )
            )[0]
        if shift is not None:
            dvf += shift.astype(np.float32).reshape(-1, *[1] * (dvf.ndim - 1))
        return dvf

    def region_halo(self, stage: str, region_size: int) -> int:
        """The pixels a region of ``region_size`` of ``stage`` is read with around it: one radius of its models'
        receptive field, which a feature reads around it, and one more for the fine stage in Jacobian mode, whose
        gradient goes back through the network. A model that sees whole images reads a quarter of a region around it,
        as the patches of a prediction overlap."""
        radii = []
        for model in self._feature_models[stage]:
            try:
                radii.append((model.receptive_field - 1) // 2)
            except MeasureError:  # no receptive field: the whole image
                radii.append(region_size // 4)
        radius = max(radii, default=0)
        return 2 * radius if stage == "fine" and self._mode == "Jacobian" else radius

    def fitting_region(self, stage: str, region_size: int, size: Sequence[int]) -> int:
        """The side of the boxes ``stage`` reads the pair by: the largest, from ``region_size`` to the image, whose
        largest read (a box and its halo, cut at the image, as itk-impact lays the boxes) is no larger than one of
        ``region_size``. A model with a wide receptive field makes every box read most of the image: one box then
        reads it once, where boxes of ``region_size`` read it again each, on as much memory. The result does not
        depend on the boxes."""

        def boxes(side: int, extent: int) -> list[tuple[int, int]]:
            # itk-impact lays whole cells from the first pixel, the last box taken to the image's end: the fine stage's
            # pool ``grid_shrink`` pixels (its UniformPoolWindows), a box the side rounded to the nearest cell
            # (llround); the coarse stage's are ``grid_spacing`` pixels, a box the cells the side holds whole.
            from ..native import cells_along

            if stage == "fine":
                cell = max(1, self._grid_shrink)
                per = max(1, math.floor(side / cell + 0.5))
            else:
                cell = max(1, self._grid_spacing)
                per = max(1, side // cell)
            cells = cells_along(extent, cell)
            return [(c * cell, extent if c + per >= cells else (c + per) * cell) for c in range(0, cells, per)]

        def read(side: int) -> int:
            halo = self.region_halo(stage, side)
            return math.prod(
                max(min(extent, stop + halo) - max(0, start - halo) for start, stop in boxes(side, extent))
                for extent in size
            )

        # ponytail: a box is also the least a step takes when the pooled maps are in files, where a grown one steps
        # the whole grid at once; a size of its own for the steps needs itk-impact.
        allowed = read(region_size)
        return max(
            side for side in [*range(region_size, max(size), 8), max(size), region_size] if read(side) <= allowed
        )

    def refine_by_regions(
        self,
        fixed: Path,
        moving: Path,
        fixed_mask: Path | None,
        moving_mask: Path | None,
        device_index: int,
        region_size: int,
        field: Path,
        samples: int | None = None,
        inside: int | None = None,
    ) -> "RegionRefinement":
        """The engine's stages on the native pair, read by regions (itk-impact's ``RegionSize``): ``fixed`` and
        ``moving`` are files an ITK reader streams (the HDF5 twins of ``native.write_twin``), each mask on its image's
        grid. The coarse stage, when the engine has one, runs by regions first (one pass pools the native features to
        its coarse grid, its cost volume is built by boxes of that grid) and its field starts the fine stage's control
        grid. One pass over the boxes pools the native features to the control grid. The stages take what the device
        holds: the pooled maps on it where they fit its budget, in files beside ``field`` otherwise. The fine stage runs
        the engine's own iterations on them, every cell stepped by bricks when they are in files. With ``samples``,
        its similarity reads that many points at every iteration, drawn anew at each one, as elastix's metric does:
        cells of the control grid in Static mode, pixels in Jacobian mode, among the ``inside`` pixels of the fixed
        mask when the stage reads it; every cell still steps. The coarse stage is no iteration: one pass, its cost volume built by boxes of a fixed size. The field on the
        control grid is written beside ``field`` (``ControlGrid.mha``); the dense field on the fixed grid is written
        to ``field`` by regions, by an ITK streaming writer. The models' receptive field sets the halo read around a
        box. An engine with the coarse stage alone writes that stage's field, interpolated from its grid region by
        region. Needs itk-impact 0.2 (``SetRegionSize``)."""
        self.check_gradients()
        if not self._deformable_masked:  # no stage reads them
            fixed_mask = moving_mask = None
        require_regions()
        device = f"cuda:{device_index}" if device_index >= 0 else "cpu"

        def budget() -> int:
            """Half the device's free memory as a stage starts, which its pooled maps stay on the device within:
            itk-impact's own rule, which a build without the CUDA headers cannot apply (it reads no device memory and
            keeps nothing there). 0 leaves it its default."""
            return torch.cuda.mem_get_info(device_index)[0] // 2 if device_index >= 0 else 0

        itk.MultiThreaderBase.SetGlobalDefaultNumberOfThreads(sitk.ProcessObject.GetGlobalDefaultNumberOfThreads())
        readers = []  # ITK images hold their producer weakly: the readers live as long as the filter reads them

        def reader(path: Path, image_type):
            source = itk.ImageFileReader[image_type].New(FileName=str(path))
            source.UseStreamingOn()
            source.UpdateOutputInformation()
            readers.append(source)
            return source.GetOutput()

        from ..native import read_information

        dimension = read_information(fixed).GetDimension()  # the pair's, a plane or a volume
        fixed_image = reader(fixed, _image_f(dimension))
        moving_image = reader(moving, _image_f(dimension))
        mask_type = itk.Image[itk.UC, dimension]
        fixed_mask_image = reader(fixed_mask, mask_type) if fixed_mask is not None else None
        moving_mask_image = reader(moving_mask, mask_type) if moving_mask is not None else None
        if fixed_mask_image is not None and moving_mask_image is None:
            # As a run on the whole pair: a whole-image mask on the moving side, warped with it, drops the fixed
            # pixels the field sends out of the moving image. Ones wherever the moving image is, computed as a box
            # asks for them.
            ones = itk.BinaryThresholdImageFilter[_image_f(dimension), mask_type].New(Input=moving_image, InsideValue=1)
            ones.UpdateOutputInformation()
            readers.append(ones)
            moving_mask_image = ones.GetOutput()
        shift = None
        if self._moments_init != "none":
            # The starting translation, its centers taken by a pass over the twins: the moving image and its mask
            # placed by it (their origin moved as they stream), and the field it leaves added to the written fields.
            from ..native import hdf5_twin, mapped_translation

            twins = [None if path is None else hdf5_twin(path) for path in (fixed, moving, fixed_mask, moving_mask)]
            shift = mapped_translation(*twins, self._moments_init)

            def placed(image, image_type):
                change = itk.ChangeInformationImageFilter[image_type].New(Input=image)
                change.SetOutputOrigin([float(v) for v in np.subtract(itk.origin(image), shift)])
                change.ChangeOriginOn()
                change.UpdateOutputInformation()
                readers.append(change)
                return change.GetOutput()

            moving_image = placed(moving_image, _image_f(dimension))
            moving_mask_image = None if moving_mask_image is None else placed(moving_mask_image, mask_type)

        def finish(output, grid) -> Path:
            """A stage's dense field written to ``field`` by regions, by an ITK streaming writer, its field on its own
            grid beside it, from where the filter keeps it (a mapped file past the device's budget), and the starting
            translation added to both."""
            _write_streamed(output, field, fixed_image)
            # Apart from the field, whatever the field is named (an output group may be ControlGrid).
            control_grid = field.parent / "control" / "ControlGrid.mha"
            control_grid.parent.mkdir(exist_ok=True)
            itk.imwrite(grid, str(control_grid))
            if shift is not None:
                from ..native import shift_field

                for path in (field, control_grid):
                    shift_field(path, shift)
            return control_grid

        size = [int(v) for v in itk.size(fixed_image)]
        regions = {stage: self.fitting_region(stage, region_size, size) for stage in set(self._stages)}
        configured = self._voxel_sampling  # the engine's own draw, back once these stages ran
        try:
            if samples is not None and "fine" in self._stages:  # counted and refused before any stage runs
                held = None
                if fixed_mask is not None:  # Static mode reads the pooled maps, a point a cell of the fixed mask
                    from ..native import cells_in, hdf5_twin

                    held = cells_in(hdf5_twin(fixed_mask), self._grid_shrink) if self._mode == "Static" else inside
                if held == 0:  # an empty fixed mask is no case: pixels that fill no cell to half
                    raise ConfigError(
                        f"The fixed mask fills no cell of the fine stage's control grid ({self._grid_shrink} voxels a "
                        "side) to half, the cells Static mode scores: itk-impact has nothing to register.",
                        "Lower grid_shrink, or choose mode Jacobian, which counts the mask's voxels.",
                    )
                self._draw(min(1.0, samples / self._points(size, held)))  # refuses what the draw cannot score
            coarse_grid, coarse_stats = None, None
            if "coarse" in self._stages:
                started = time.monotonic()
                coarse = self._new_coarse(fixed_image, moving_image, fixed_mask_image, moving_mask_image, device)
                coarse.SetRegionSize(regions["coarse"])
                coarse.SetResidentFeatureBudget(budget())
                coarse.SetRegionHalo(self.region_halo("coarse", regions["coarse"]))
                coarse.SetScratchDirectory(str(field.parent))
                # Solves, allocating no dense field.
                coarse_grid = coarse.GetCoarseGridTransform().GetDisplacementField()
                coarse_stats = (time.monotonic() - started, int(coarse.GetBytesRead()))
                if "fine" not in self._stages:
                    # The coarse stage alone: its dense field, interpolated from its grid for the regions the writer
                    # asks.
                    started = time.monotonic()
                    control_grid = finish(coarse.GetOutput(), coarse_grid)
                    return RegionRefinement(
                        control_grid=control_grid,
                        region_size=regions["coarse"],
                        metric_values=[],
                        bytes_read=coarse_stats[1],
                        streamed=(True, True),
                        iterations=0,
                        seconds=time.monotonic() - started,
                        device_peak_bytes=None,
                        resident=False,
                        coarse=coarse_stats,
                    )
            if device_index >= 0:
                torch.cuda.init()  # the peak is read off the allocator, which exists once CUDA is initialized
                torch.cuda.reset_peak_memory_stats(device_index)
            started = time.monotonic()
            grid, values, bytes_read = coarse_grid, [], 0
            for number in range(self._stages.count("fine")):  # each refines the field the one before left
                scratch = (
                    field.parent / f"fine_{number}" if number else field.parent
                )  # apart from the grid it starts from
                scratch.mkdir(exist_ok=True)
                fine = self._new_fine(fixed_image, moving_image, fixed_mask_image, moving_mask_image, device)
                readers.append(fine)  # its grid, which the next stage reads, may lie in its files
                if grid is not None:
                    fine.SetInitialDisplacementField(grid)  # read as its dense field, whatever its grid
                fine.SetRegionSize(regions["fine"])
                room = budget()
                fine.SetResidentFeatureBudget(room)
                # A brick of the steps takes what the budget leaves beside the resident maps, not an eighth of it: the
                # iterations pay a launch per brick, which small bricks leave the device waiting on.
                fine.SetBrickBytes(room)
                fine.SetScratchDirectory(str(scratch))
                fine.SetRegionHalo(self.region_halo("fine", regions["fine"]))
                grid = fine.GetControlGridTransform().GetDisplacementField()  # solves, allocating no dense field
                values += list(fine.GetMetricValuesPerIteration())
                bytes_read += int(fine.GetBytesRead())
        finally:
            self._draw(configured)
        control_grid = finish(fine.GetOutput(), grid)
        if device_index >= 0:
            torch.cuda.synchronize(device_index)
        return RegionRefinement(
            control_grid,
            regions["fine"],
            values,
            bytes_read,
            (bool(fine.GetFixedImageStreamed()), bool(fine.GetMovingImageStreamed())),
            len(values),
            time.monotonic() - started,
            int(torch.cuda.max_memory_allocated(device_index)) if device_index >= 0 else None,
            bool(fine.GetResidentFeatures()),
            coarse_stats,
        )


def tile_pass(block: dict, read: Callable[[str], str]) -> list[str] | None:
    """The ``--set`` that leave of the model ``block`` the stages a tile runs, None when none does. The coarse search
    and ``moments_init`` move the pair whole, which the global pass did: a tile runs the fine stage alone on the pair
    it brought; ``levels``, one entry per stage, loses the coarse one."""
    stages = block.get("stages", ["coarse", "fine"])
    kept = [k for k, stage in enumerate(stages) if stage != "coarse"]
    if not kept:
        return None
    lines = [f"stages={json.dumps([stages[k] for k in kept])}", "moments_init=none"]
    if (levels := block.get("levels")) and len(levels) == len(stages):  # another count: the run refuses it
        per_stage = sorted_specs(levels)
        lines.append(f"levels={json.dumps({str(i): per_stage[k] for i, k in enumerate(kept)})}")
    return lines


class RegistrationNet(PairRegistration):
    """Pairwise ConvexAdam registration as an ``add_module`` graph (fixed = branch 0, moving = branch 1, fixed mask = 2,
    moving mask = 3; masks restrict every stage's similarity, whole-image = no restriction).

    Output on the fixed grid: ``DisplacementField`` (the
    DIM-component displacement field, in mm). Geometry is attached by the predictor via
    ``same_as_group: Volume_0:Fixed``.

    ConvexAdam registers on the fixed image's own grid. Its sizes are counted in pixels of the fixed image, the same
    number along every axis whatever its spacing, as the authors' code counts them: grid_spacing,
    displacement_half_width, grid_shrink, the step learning_rate sets, the gradient regularization_weight penalizes
    and lncc_kernel. The coarse stage's cost smoothing and its NCC/LNCC window are counted in its cells,
    control_grid_smoothing in control cells. The presets' search of +/- 24 pixels is 24 mm at 1 mm, and at
    0.8 x 0.8 x 3 mm 19.2 mm in-plane and 72 mm along z.
    """

    def __init__(
        self,
        optimizer: network.OptimizerLoader = network.OptimizerLoader(),
        schedulers: dict[str, network.LRSchedulersLoader] = {
            "default:ReduceLROnPlateau": network.LRSchedulersLoader(0)
        },
        outputs_criterions: dict[str, network.TargetCriterionsLoader] = {"default": network.TargetCriterionsLoader()},
        models: dict[str, ModelSpec] = {},
        levels: Annotated[
            dict[str, LevelSpec],
            "The models of each stage ('0', '1', ...) in 'stages' order (coarse, then fine), in place of 'models' "
            "there; empty = 'models' in every stage.",
        ] = {},
        mode: Mode = "Static",
        normalize: Normalize = True,
        feature_map_update_interval: FeatureMapUpdateInterval = -1,
        lncc_kernel: LNCCKernel = 5,
        overlap: Annotated[
            int | None,
            "Has no effect: the feature model runs on the whole image in one piece, with no patch to overlap. "
            "Accepted so that a configuration setting it still loads.",
        ] = None,
        mixed_precision: MixedPrecision = False,
        grid_spacing: Annotated[
            int,
            Range(1, 512),
            "Coarse stage: the cell size of the grid its discrete search runs on (one displacement per cell, then "
            "upsampled), in voxels along every axis. Smaller = a finer coarse field and far more memory: "
            "(2 x half-width + 1)^3 / grid_spacing^3 floats per voxel.",
        ] = 6,
        displacement_half_width: Annotated[
            int,
            Range(1, 512),
            "Coarse stage: half-width of the discrete search in cells, so it captures displacement_half_width x "
            "grid_spacing voxels each way along every axis (24 with the presets' 4 x 6). Raise it for larger motion; "
            "memory grows as (2 x half-width + 1)^3.",
        ] = 4,
        balance_coarse_layers: Annotated[
            bool,
            "Coarse stage: divide each layer by its spread over the candidate displacements (the mean over the cells "
            "of its cost's range, measured on the first cost volume), times layers_weight, so that every layer moves "
            "the search alike, their total spread staying the raw one the coupling is calibrated on; a layer that "
            "does not vary weighs 0 (off = the raw costs, weighed by layers_weight alone). Experimental.",
        ] = False,
        deformable_masked: Annotated[
            bool,
            "Restrict the coarse and fine stages to the masks. False reads the whole image, the masks left unread, "
            "as ConvexAdam's authors run it (use_mask=False).",
        ] = True,
        iterations: Annotated[
            int,
            Range(0, 100000),
            "Fine stage: Adam steps; higher = more converged, slower.",
        ] = 80,
        learning_rate: Annotated[
            float,
            Range(0.0, 100.0),
            "Fine stage: Adam step size, in voxels per step along every axis (the control grid holds full-resolution "
            "displacements: ConvexAdam's step 1 on its half-resolution grid is 2 here). Higher converges faster but "
            "can oscillate.",
        ] = 2.0,
        regularization_weight: Annotated[
            float,
            Range(0.0, 1000.0),
            "Fine stage: weight of the diffusion regulariser, the squared gradient of the smoothed control grid in "
            "voxels per voxel (ConvexAdam's lambda); higher = smoother, lower = more flexible but risks folding.",
        ] = 1.25,
        grid_shrink: Annotated[
            int,
            Range(1, 128),
            "Fine stage: the spacing of the Adam control grid, in voxels along every axis (ConvexAdam's "
            "grid_sp_adam, 2); higher = a coarser, smoother, faster refinement.",
        ] = 2,
        control_grid_smoothing: Annotated[
            int,
            Range(0, 8),
            "Fine stage: 3x3x3 average-pool passes over the control grid at every Adam iteration, in control cells, "
            "which is what keeps the field smooth while it moves: ConvexAdam applies three, and the same smoothing "
            "shapes the regulariser. 0 optimises the grid unsmoothed.",
        ] = 3,
        stages: Annotated[
            list[str],
            "Stages to run: 'coarse' (discrete coupled-convex search, from scratch) then 'fine' (Adam "
            "refinement of the running field, or of zero when it runs alone); drop 'fine' for a fast coarse "
            "field. A 'coarse' after a 'fine' is refused: it would throw the refinement away.",
        ] = ["coarse", "fine"],
        moments_init: Annotated[
            Literal["cof", "com", "none"],
            "Translation the moving image starts from, as ANTs' -r [fixed,moving,N]: 'cof' aligns the frames' "
            "centres (N=0), 'com' the centres of mass of the intensities (N=1), 'none' leaves the pair as it comes, "
            "as ConvexAdam does. For a pair that does not overlap within the coarse search "
            "(displacement_half_width x grid_spacing voxels each way); nothing is optimised before the stages.",
        ] = "none",
        voxel_sampling: Annotated[
            float,
            Range(0.001, 1.0),
            "Fine stage: share of the voxels the similarity reads at each Adam iteration, drawn anew at random with "
            "'seed' (1 = every voxel). Static compares the features at those points only; Jacobian runs each network on "
            "the patch of its receptive field around each of them, as elastix does. Point-wise distances only (not "
            "LNCC). Experimental.",
        ] = 1.0,
        seed: Annotated[
            int,
            "Seed of torch's generator inside itk-impact. A GPU run is not bit-reproducible whatever the seed "
            "(grid_sample's backward accumulates in any order).",
        ] = 42,
    ) -> None:
        if "KONFAI_CONFIG_PATH" in os.environ:  # bound from a config file: the keys it sets beside the arguments
            with Config(os.environ["KONFAI_CONFIG_PATH"]) as block:
                refuse_linear_keys(block.config or {})
        per_stage = level_models(models, levels, len(stages), "ConvexAdam")
        if any(stage == "fine" and given != per_stage[-1] for stage, given in zip(stages, per_stage, strict=True)):
            raise ConfigError(
                "ConvexAdam: the 'fine' stages have different models under 'levels', and the engine keeps one set.",
                "Give every 'fine' stage the same models.",
            )
        engine = ConvexAdamEngine(
            dict(zip(stages, per_stage, strict=True)),
            mixed_precision,
            grid_spacing,
            displacement_half_width,
            iterations,
            learning_rate,
            regularization_weight,
            grid_shrink,
            control_grid_smoothing,
            stages,
            seed,
            mode,
            normalize,
            feature_map_update_interval,
            lncc_kernel,
            voxel_sampling,
            balance_coarse_layers,
            deformable_masked,
            moments_init,
        )
        super().__init__(engine, optimizer, schedulers, outputs_criterions, fuse_texpr=False)


@dataclass
class RegionRefinement:
    """What ``ConvexAdamEngine.refine_by_regions`` hands back: the file of the field on the control grid, and what
    the run measured."""

    control_grid: Path
    #: The side of the fine stage's boxes (``fitting_region``).
    region_size: int
    metric_values: list[float]
    bytes_read: int
    streamed: tuple[bool, bool]
    iterations: int
    seconds: float
    device_peak_bytes: int | None
    #: Whether the pooled feature maps stayed on the device (the dense iterations on them) or every iteration read
    #: its boxes.
    resident: bool
    #: The coarse stage's seconds and bytes read, when the engine has one (it runs by regions before the fine one).
    coarse: tuple[float, int] | None = None


def require_regions() -> None:
    """Refuse an itk-impact whose fine stage cannot run by regions (``SetRegionSize``, 0.2 and later)."""
    if not hasattr(_fine_registration_type(DIM).New(), "SetRegionSize"):
        raise MeasureError(
            "The fine stage by regions needs itk-impact 0.2 or later.",
            "Install the itk-impact the preset's requirements.txt names, beside the torch its wheels are built"
            " against.",
        )


def control_cells(size: Sequence[int], grid_shrink: int) -> int:
    """The cells of the control grid the fine stage lays on a fixed grid of ``size`` pixels, as itk-impact counts
    them: ``size // shrink`` along every axis."""
    from ..native import cells_along

    return math.prod(cells_along(extent, grid_shrink) for extent in size)


def _write_streamed(output, field: Path, fixed_image) -> None:
    """Write a stage's dense field on the fixed grid to ``field`` by slabs, each computed as the writer asks for it."""
    dimension = fixed_image.GetImageDimension()
    writer = itk.ImageFileWriter[itk.Image[itk.Vector[itk.F, dimension], dimension]].New(
        Input=output, FileName=str(field)
    )
    voxels = math.prod(itk.size(fixed_image))
    writer.SetNumberOfStreamDivisions(max(1, math.ceil(voxels * dimension * 4 / _SLAB_BYTES)))
    writer.Update()
