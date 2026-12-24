# Copyright (c) 2026 Valentin Boussot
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

"""The ConvexAdam engine (itk-impact): what reaches the itk-impact filters, and the field it returns."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import SimpleITK as sitk
import torch
from konfai.utils.dataset import Attribute

pytest.importorskip("itk")

from impact_reg_konfai.models import convexadam


def _net(tmp_path: Path, models: dict | None = None, **kwargs) -> convexadam.RegistrationNet:
    """A ``RegistrationNet`` over a local model file: nothing is downloaded, nothing is loaded until a run."""
    model = tmp_path / "model.pt"
    model.write_bytes(b"jit")
    if models is None:
        models = {"0": convexadam.ModelSpec(ref=str(model))}
    return convexadam.RegistrationNet(models=models, **kwargs)


def _ct_phantom(shift_mm=(0.0, 0.0, 0.0)) -> sitk.Image:
    """A CT-like body in HU (air, soft tissue, an organ, a bone) on an oblique, anisotropic grid, the anatomy moved
    by ``shift_mm``: ``phantom(shift)(p) = phantom()(p - shift)``."""
    image = sitk.Image([48, 40, 32], sitk.sitkFloat32)
    image.SetSpacing((2.5, 2.5, 3.0))
    image.SetOrigin((-60.0, -50.0, -40.0))
    rotation = sitk.VersorTransform((0.0, 0.0, 1.0), np.deg2rad(20.0))
    image.SetDirection(rotation.GetMatrix())
    z, y, x = np.indices(image.GetSize()[::-1], dtype=float)
    index = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)
    origin, direction = np.array(image.GetOrigin()), np.array(image.GetDirection()).reshape(3, 3)
    p = (origin + (index * np.array(image.GetSpacing())) @ direction.T - np.array(shift_mm)).T.reshape(3, *x.shape)
    centre = np.array(image.TransformContinuousIndexToPhysicalPoint([23.5, 19.5, 15.5]))[:, None, None, None]
    r = p - centre
    hu = np.full(x.shape, -1000.0)
    hu[(r[0] / 50) ** 2 + (r[1] / 38) ** 2 + (r[2] / 30) ** 2 < 1] = 40.0
    hu[((r[0] - 15) ** 2 + (r[1] + 8) ** 2 + (r[2] - 5) ** 2) < 12**2] = 70.0
    hu[((r[0] + 5) / 7) ** 2 + ((r[1] - 20) / 7) ** 2 + (r[2] / 25) ** 2 < 1] = 800.0
    phantom = sitk.GetImageFromArray(hu.astype(np.float32))
    phantom.CopyInformation(image)
    return sitk.SmoothingRecursiveGaussian(phantom, 2.0)


def test_each_model_configuration_carries_its_voxel_size_and_feature_normalization(tmp_path: Path, monkeypatch) -> None:
    # voxel_size reaches itk-impact, which resamples the image to it before the model (absent: 0, the image as it
    # is), and the feature normalization rides on the configuration, per model.
    built: list[list] = []

    class _Configuration:
        def __init__(self, *args) -> None:
            built.append(list(args))

        def SetFeatureNormalization(self, value: str) -> None:
            built[-1].append(value)

    monkeypatch.setattr(convexadam, "_engine_class", lambda name: _Configuration)
    monkeypatch.setattr(convexadam, "_itk_impact_predates_its_stages", lambda: False)
    model = str(tmp_path / "model.pt")
    models = {
        "0": convexadam.ModelSpec(ref=model),
        "1": convexadam.ModelSpec(ref=model, voxel_size=[2.0, 2.0, 2.0], feature_normalization="l2"),
    }
    engine = _net(tmp_path, models=models)["Registration"]._engine

    engine._model_configurations("fine", 3)

    path = str((tmp_path / "model.pt").resolve())
    assert built == [
        [path, 3, 1, [0, 0, 0], [0.0, 0.0, 0.0], [0, 0, 0], [True], False, "none"],
        [path, 3, 1, [0, 0, 0], [2.0, 2.0, 2.0], [0, 0, 0], [True], False, "l2"],
    ]


@pytest.mark.parametrize("settings", ["", "      overlap: 2\n"])
def test_a_configuration_loads_with_or_without_the_setting_that_does_nothing(
    tmp_path: Path, monkeypatch, settings: str
) -> None:
    # overlap never had an effect (the model runs on the whole fixed image), so the presets may drop it; a config
    # that still sets it (fidopt-registration's ConvexAdam_MIND) must keep loading.
    model = tmp_path / "model.pt"
    model.write_bytes(b"jit")
    config = tmp_path / "Prediction.yml"
    config.write_text(
        f"Predictor:\n  Model:\n    RegistrationNet:\n      models:\n        '0':\n          ref: {model}\n{settings}",
        encoding="utf-8",
    )
    monkeypatch.setenv("KONFAI_config_file", str(config))
    monkeypatch.setenv("KONFAI_CONFIG_MODE", "Done")
    from konfai.utils.config import apply_config

    net = apply_config("Predictor.Model.RegistrationNet")(convexadam.RegistrationNet)()

    assert [model.model_path for model in net["Registration"]._engine._feature_models["fine"]] == [str(model.resolve())]


def test_a_configuration_of_the_former_affine_pre_alignment_is_refused_by_name(tmp_path: Path, monkeypatch) -> None:
    # A preset that still asks for the affine would otherwise register without it, the key only warned about: the
    # build refuses it, naming what replaces it, and leaves the file as it was.
    model = tmp_path / "model.pt"
    model.write_bytes(b"jit")
    config = tmp_path / "Prediction.yml"
    config.write_text(
        f"Predictor:\n  Model:\n    RegistrationNet:\n      linear: true\n      models:\n        '0':\n          ref: {model}\n",
        encoding="utf-8",
    )
    before = config.read_bytes()
    monkeypatch.setenv("KONFAI_config_file", str(config))
    monkeypatch.setenv("KONFAI_CONFIG_MODE", "Done")
    from konfai.utils.config import apply_config, strict_config
    from konfai.utils.errors import ConfigError

    with pytest.raises(ConfigError, match="moments_init"), strict_config("Predictor", refuse=False):
        apply_config("Predictor.Model.RegistrationNet")(convexadam.RegistrationNet)()
    assert config.read_bytes() == before


def test_a_tile_the_fixed_mask_does_not_reach_gets_a_zero_field_through_the_graph(tmp_path: Path, monkeypatch) -> None:
    # The graph module dropped the masks, so the engine's empty-mask shortcut never ran from a prediction and a
    # tiled run fitted every tile of background.
    class Registered(Exception):
        """The engine went past its masks, to its first step on the pair."""

    def registered() -> None:
        raise Registered

    geometry = Attribute()
    geometry["Origin"] = np.array([3.0, -1.0, 7.0])
    geometry["Spacing"] = np.array([0.5, 0.5, 2.0])
    geometry["Direction"] = np.eye(3).flatten()
    image = torch.rand(1, 1, 4, 5, 6)

    def field(**net) -> torch.Tensor:
        registration = _net(tmp_path, **net)["Registration"]
        monkeypatch.setattr(registration._engine, "check_gradients", registered)
        return registration(
            image, image, torch.zeros_like(image), torch.ones_like(image), attributes=[[geometry] for _ in range(4)]
        )

    empty = field()
    assert empty.shape == (1, 3, 4, 5, 6) and not empty.any()
    # deformable_masked off: nothing reads the mask, so the whole image registers.
    with pytest.raises(Registered):
        field(deformable_masked=False)


def _stages(tmp_path: Path, monkeypatch, masks: tuple = (None, None), **net) -> tuple["_Filter", "_Filter"]:
    """Run both stages of a ``RegistrationNet`` on filters that record what they are set to."""
    coarse, fine = _Filter(), _Filter()
    monkeypatch.setattr(convexadam, "_coarse_registration_type", lambda dimension: SimpleNamespace(New=lambda: coarse))
    monkeypatch.setattr(convexadam, "_fine_registration_type", lambda dimension: SimpleNamespace(New=lambda: fine))
    engine = _net(tmp_path, **net)["Registration"]._engine
    monkeypatch.setattr(engine, "_model_configurations", lambda stage, dimension: [])
    image = SimpleNamespace(GetImageDimension=lambda: 3)
    engine._run_stages(image, image, *masks, "cpu")
    return coarse, fine


def test_each_model_s_settings_reach_every_layer_it_keeps_in_both_stages(tmp_path: Path, monkeypatch) -> None:
    # itk-impact indexes the distance, weight, PCA and channel subset by kept layer across the models. Passed one
    # per model, a model keeping two layers handed its second layer the next model's settings; and the coarse
    # stage took neither the weights nor the PCA nor the subset.
    model = str(tmp_path / "model.pt")
    two_layers = convexadam.ModelSpec(
        ref=model, layers_mask="0110", distance="Dice", layers_weight=[2.0], pca=4, subset_features=3
    )
    one_layer = convexadam.ModelSpec(ref=model, layers_mask="1", distance="LNCC", layers_weight=[0.5])

    coarse, fine = _stages(tmp_path, monkeypatch, models={"0": two_layers, "1": one_layer})

    for stage in (coarse, fine):
        assert stage.calls["SetLayersWeight"] == ([2.0, 2.0, 0.5],)
        assert stage.calls["SetPCA"] == ([4, 4, 0],)
        assert stage.calls["SetSubsetFeatures"] == ([3, 3, 0],)
    # The coarse cost stays raw whatever `normalize` says: its coupling coefficients are absolute.
    assert coarse.calls["SetNormalizeLosses"] == (False,) and fine.calls["SetNormalizeLosses"] == (True,)
    assert fine.calls["SetDistance"] == (["Dice", "Dice", "LNCC"],)


def test_balance_coarse_layers_reaches_the_coarse_stage_alone(tmp_path: Path, monkeypatch) -> None:
    # Off until an MR/CT measurement adopts it; either way the coarse cost is never divided by its value at zero
    # displacement, which multiplied the TotalSegmentator head by 453 and folded the MR/CT coarse stage.
    coarse, fine = _stages(tmp_path, monkeypatch)
    assert coarse.calls["SetBalanceLosses"] == (False,) and "SetBalanceLosses" not in fine.calls
    coarse, _ = _stages(tmp_path, monkeypatch, balance_coarse_layers=True)
    assert coarse.calls["SetBalanceLosses"] == (True,) and coarse.calls["SetNormalizeLosses"] == (False,)


def test_each_mask_reaches_both_stages_and_no_mask_sets_nothing(tmp_path: Path, monkeypatch) -> None:
    # Dropped at one stage, a mask still changes the field through the other: only the calls tell.
    fixed_mask, moving_mask = object(), object()
    for stage in _stages(tmp_path, monkeypatch, masks=(fixed_mask, moving_mask)):
        assert stage.calls["SetFixedMask"] == (fixed_mask,) and stage.calls["SetMovingMask"] == (moving_mask,)
    for stage in _stages(tmp_path, monkeypatch):
        assert "SetFixedMask" not in stage.calls and "SetMovingMask" not in stage.calls


def test_a_weight_per_kept_layer_reaches_each(tmp_path: Path, monkeypatch) -> None:
    model = str(tmp_path / "model.pt")
    coarse, _ = _stages(
        tmp_path,
        monkeypatch,
        models={"0": convexadam.ModelSpec(ref=model, layers_mask="011", layers_weight=[1.0, 3.0])},
    )
    assert coarse.calls["SetLayersWeight"] == ([1.0, 3.0],)


def test_the_loss_settings_reach_the_fine_stage(tmp_path: Path, monkeypatch) -> None:
    coarse, fine = _stages(
        tmp_path, monkeypatch, mode="Jacobian", normalize=False, feature_map_update_interval=20, lncc_kernel=7
    )
    assert fine.calls["SetMode"] == ("Jacobian",)
    assert coarse.calls["SetNormalizeLosses"] == fine.calls["SetNormalizeLosses"] == (False,)
    assert fine.calls["SetFeatureMapUpdateInterval"] == (20,)
    assert fine.calls["SetLNCCKernel"] == (7,)


def test_voxel_sampling_reaches_the_fine_stage(tmp_path: Path, monkeypatch) -> None:
    # Refused where it means nothing. In Jacobian mode each model runs on the patch of its receptive field around each
    # point, which a local model with no registry entry cannot size.
    _, fine = _stages(tmp_path, monkeypatch, voxel_sampling=0.1)
    assert fine.calls["SetSamplingPercentage"] == (0.1,)
    _, fine = _stages(tmp_path, monkeypatch)
    assert fine.calls["SetSamplingPercentage"] == (1.0,)
    with pytest.raises(ValueError, match="cannot be sized"):
        _net(tmp_path, voxel_sampling=0.1, mode="Jacobian")
    with pytest.raises(ValueError, match="LNCC"):
        _net(tmp_path, {"0": convexadam.ModelSpec(ref=str(tmp_path / "model.pt"), distance="LNCC")}, voxel_sampling=0.1)


def test_each_stage_takes_its_level_s_models(tmp_path: Path, monkeypatch) -> None:
    # levels replaces models stage by stage, in 'stages' order: here MIND alone in the coarse search, MIND and a
    # second model in the refinement.
    model = str(tmp_path / "model.pt")
    mind = convexadam.ModelSpec(ref=model)
    other = convexadam.ModelSpec(ref=model, layers_mask="01", distance="L1")
    levels = {"0": convexadam.LevelSpec(models={"0": mind}), "1": convexadam.LevelSpec(models={"0": mind, "1": other})}

    coarse, fine = _stages(tmp_path, monkeypatch, levels=levels)

    assert coarse.calls["SetLayersWeight"] == ([1.0],)
    assert fine.calls["SetLayersWeight"] == ([1.0, 1.0],)
    assert fine.calls["SetDistance"] == (["L2", "L1"],)
    with pytest.raises(ValueError, match="one per level"):
        _net(tmp_path, levels={"0": levels["0"]})
    from konfai.utils.errors import ConfigError

    chain = ["coarse", "fine", "fine"]
    _net(tmp_path, levels={**levels, "2": levels["1"]}, stages=chain)
    with pytest.raises(ConfigError, match="keeps one set"):
        _net(tmp_path, levels={**levels, "2": levels["0"]}, stages=chain)


def test_a_mask_takes_its_image_s_grid_where_it_lies_on_it_and_is_resampled_onto_it_elsewhere() -> None:
    # It took the image's header whatever its grid: one of another size raised, one elsewhere was moved onto the image.
    image = sitk.Image([10, 10, 10], sitk.sitkFloat32)
    rounded = sitk.Image([10, 10, 10], sitk.sitkUInt8) + 3
    rounded.SetOrigin((1e-6, 0.0, 0.0))  # KonfAI's Attribute round-trip
    shifted = sitk.Image([10, 10, 10], sitk.sitkUInt8) + 1
    shifted.SetOrigin((5.0, 0.0, 0.0))
    larger = sitk.Image([12, 10, 10], sitk.sitkUInt8) + 1
    larger.SetOrigin((-7.0, 0.0, 0.0))

    assert convexadam._binary_mask(rounded, image).GetOrigin() == image.GetOrigin()
    assert (sitk.GetArrayFromImage(convexadam._binary_mask(rounded, image)) == 1).all()
    for mask, inside in ((shifted, slice(5, None)), (larger, slice(None, 5))):
        on_grid = convexadam._binary_mask(mask, image)
        expected = np.zeros((10, 10, 10), dtype=np.uint8)
        expected[..., inside] = 1
        assert on_grid.GetOrigin() == image.GetOrigin() and np.array_equal(sitk.GetArrayFromImage(on_grid), expected)


def _saved(model: torch.jit.ScriptModule, stem: Path) -> str:
    """``model`` saved as its 3-D and its 2-D version (the one a plane takes, ``impact_loss.plane_model``): it reads
    either; the 3-D one's path."""
    for dims in ("2D", "3D"):
        model.save(str(stem.with_name(f"{stem.name}_{dims}.pt")))
    return str(stem.with_name(f"{stem.name}_3D.pt"))


def _intensity_model(tmp_path: Path) -> str:
    """A TorchScript feature model returning the image, scaled so the data term outweighs the regulariser the way
    MIND's features do."""

    class Intensity(torch.nn.Module):
        def forward(self, image: torch.Tensor) -> list[torch.Tensor]:
            return [10.0 * image]

    return _saved(torch.jit.script(Intensity()), tmp_path / "intensity")


def _box_model(tmp_path: Path) -> str:
    """A TorchScript feature model with a receptive field of 3 voxels: the image's mean over 3^3, scaled as
    ``_intensity_model``'s."""

    class Box(torch.nn.Module):
        def forward(self, image: torch.Tensor) -> list[torch.Tensor]:
            if image.dim() == 4:  # a plane
                return [10.0 * torch.nn.functional.avg_pool2d(image, 3, stride=1, padding=1, count_include_pad=True)]
            return [10.0 * torch.nn.functional.avg_pool3d(image, 3, stride=1, padding=1, count_include_pad=True)]

    return _saved(torch.jit.script(Box()), tmp_path / "box")


def _twin(root: Path, name: str, image: sitk.Image, dtype: str = "float32") -> Path:
    """``image`` as the region route reads it: the HDF5 twin of the staged image, under ``root``."""
    from impact_reg_konfai import impact_reg as reg
    from impact_reg_konfai.native import write_twin
    from konfai.utils.dataset import Dataset

    sitk.WriteImage(image, str(root / f"{name}.mha"))
    path, _, backend = reg._stage_group(root / "stage", name, {"P000": root / f"{name}.mha"}).rpartition(":")
    return write_twin(Dataset(path, backend), name, "P000", root / f"{name}.h5", dtype=dtype)


def _twins(root: Path, fixed: sitk.Image, moving: sitk.Image) -> list[Path]:
    """The pair as the region route reads it: the HDF5 twins of its staged images, under ``root``."""
    return [_twin(root, "Fixed", fixed), _twin(root, "Moving", moving)]


def _voxelwise(engine) -> None:
    """Every model of ``engine`` read voxel by voxel: no halo around a box."""
    for stage_models in engine._feature_models.values():
        for model in stage_models:
            model.fov = [1]


def _body(image: sitk.Image) -> sitk.Image:
    """The phantom's body (over 500 once 1000 is added, air at 0), as the label 3: a label map, not a 0/1 mask."""
    return sitk.Cast(image > 500, sitk.sitkUInt8) * 3


@pytest.mark.slow  # itk-impact runs the whole chain on the CPU, ITK's modules load first
def test_a_mask_restricts_both_stages_and_a_whole_image_one_changes_nothing(tmp_path: Path, monkeypatch) -> None:
    # itk-impact had no mask API, and the engine registered the whole image whatever the mask. A whole-image mask,
    # konfai-apps' default when none is given (on the FIXED grid for both sides), must leave the run bit for bit.
    import itk

    if not hasattr(itk, "ImpactFineRegistration"):
        pytest.skip("itk-impact is not installed")
    fixed, moving = _ct_phantom() + 1000.0, _ct_phantom((4.0, -3.0, 5.0)) + 1000.0
    models = {"0": convexadam.ModelSpec(ref=_intensity_model(tmp_path), distance="L1")}
    settings = {"grid_spacing": 2, "displacement_half_width": 2, "iterations": 10}
    engine = _net(tmp_path, models=models, **settings)["Registration"]._engine
    whole = sitk.Cast(fixed * 0 + 1, sitk.sitkUInt8)
    array = np.zeros(fixed.GetSize()[::-1], dtype=np.uint8)
    array[..., :24] = 1
    half = sitk.GetImageFromArray(array)
    half.CopyInformation(fixed)

    free = engine.register(fixed, moving, -1)

    assert np.array_equal(engine.register(fixed, moving, -1, whole, whole), free)
    assert not np.allclose(engine.register(fixed, moving, -1, half, None), free, atol=1e-3)
    # Balanced, the coarse stage measures each layer's spread over the candidates (one layer here).
    made = []
    real = convexadam._coarse_registration_type()
    monkeypatch.setattr(
        convexadam,
        "_coarse_registration_type",
        lambda dimension: SimpleNamespace(New=lambda: made.append(real.New()) or made[-1]),
    )
    engine = _net(tmp_path, models=models, stages=["coarse"], balance_coarse_layers=True, **settings)
    engine["Registration"]._engine.register(fixed, moving, -1, _body(fixed), None)
    assert made[0].GetBalanceLosses() and len(made[0].GetLayerSpreads()) == 1 and made[0].GetLayerSpreads()[0] > 0


@pytest.mark.slow  # the engine loads ITK's modules
def test_each_mask_reaches_the_filters_on_the_grid_of_the_image_handed_with_it(tmp_path: Path, monkeypatch) -> None:
    # The engine hands the filters the pair with its voxel axes in LPS order: a mask left on the grid it came on would
    # restrict other voxels than its image's. Each must reach them on its image's grid, over the same anatomy,
    # binarised.
    import itk

    fixed = sitk.PermuteAxes(_ct_phantom() + 1000.0, [1, 0, 2])  # axes out of LPS order
    moving = sitk.Flip(_ct_phantom((8.0, -6.0, 10.0)) + 1000.0, [True, False, True])[2:, 1:, :]  # another grid
    engine = _net(tmp_path)["Registration"]._engine
    handed = {}

    def run_stages(fixed_itk, moving_itk, fixed_mask, moving_mask, device):
        handed.update(fixed=(fixed_itk, fixed_mask), moving=(moving_itk, moving_mask))
        return engine._zero_field(fixed_itk)

    monkeypatch.setattr(engine, "_run_stages", run_stages)
    engine.register(fixed, moving, -1, _body(fixed), _body(moving))

    assert list(handed["fixed"][0].GetLargestPossibleRegion().GetSize()) == [48, 40, 32]  # back in LPS order
    for image, mask in handed.values():
        for query in ("GetOrigin", "GetSpacing"):
            assert np.allclose(getattr(mask, query)(), getattr(image, query)())
        assert np.allclose(itk.array_from_matrix(mask.GetDirection()), itk.array_from_matrix(image.GetDirection()))
        body, voxels = itk.array_view_from_image(mask), itk.array_view_from_image(image)
        assert body.shape == voxels.shape and body.dtype == np.uint8 and np.unique(body).tolist() == [0, 1]
        # The same voxels as the image's body: nothing was resampled.
        assert np.mean(body.astype(bool) == (voxels > 500)) > 0.9999


@pytest.mark.slow  # the engine loads ITK's modules
def test_a_fixed_mask_alone_gives_the_moving_side_a_whole_image_mask(tmp_path: Path, monkeypatch) -> None:
    # As FireANTs: once a fixed mask restricts the metric, the fixed voxels the field sends out of the moving image
    # stop counting, which only a moving mask tells itk-impact. A moving mask alone leaves the fixed side unmasked.
    import itk

    fixed, moving = _ct_phantom() + 1000.0, _ct_phantom((4.0, -3.0, 5.0)) + 1000.0
    engine = _net(tmp_path)["Registration"]._engine
    handed: list = []

    def run_stages(fixed_itk, moving_itk, fixed_mask, moving_mask, device):
        handed[:] = [moving_itk, fixed_mask, moving_mask]
        return engine._zero_field(fixed_itk)

    monkeypatch.setattr(engine, "_run_stages", run_stages)
    engine.register(fixed, moving, -1, _body(fixed), None)
    moving_itk, _, moving_mask = handed
    assert moving_mask.GetLargestPossibleRegion().GetSize() == moving_itk.GetLargestPossibleRegion().GetSize()
    assert (itk.array_view_from_image(moving_mask) == 1).all()
    engine.register(fixed, moving, -1, None, _body(moving))
    assert handed[1] is None and handed[2] is not None


class _Filter:
    """An itk-impact filter that records what it is set to."""

    def __init__(self) -> None:
        self.calls: dict[str, tuple] = {}

    def __getattr__(self, name: str):
        def call(*args):
            self.calls[name] = args
            return SimpleNamespace(DisconnectPipeline=lambda: None)

        return call


def test_a_negative_layer_weight_fails_at_build(tmp_path: Path) -> None:
    # It rewarded the dissimilarity of its layer.
    models = {"0": convexadam.ModelSpec(ref=str(tmp_path / "model.pt"), layers_weight=[-1.0])}
    with pytest.raises(ValueError, match="layers_weight must be non-negative"):
        _net(tmp_path, models=models)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"models": {}}, "at least one feature model"),
        ({"stages": ["fine", "coarse"]}, "not a ConvexAdam chain"),
        ({"stages": ["coarse", "affine"]}, "not a ConvexAdam chain"),
        ({"stages": []}, "nothing to register"),
        ({"grid_spacing": 0}, "grid_spacing must be at least 1"),
        ({"grid_shrink": 0}, "grid_shrink must be at least 1"),
        ({"lncc_kernel": 4}, "lncc_kernel must be odd"),
        ({"mode": "Online"}, "mode must be 'Static' or 'Jacobian'"),
        ({"moments_init": "centre"}, "moments_init must be 'cof', 'com' or 'none'"),
    ],
)
def test_a_configuration_convexadam_cannot_run_fails_at_build(tmp_path: Path, overrides: dict, message: str) -> None:
    # Each ran silently or failed only at the first case: no model compared raw intensities, a coarse stage after
    # the fine one discarded it, an unknown stage raised after the downloads, an empty chain returned the identity,
    # a zero grid spacing divided by zero inside itk-impact.
    with pytest.raises(ValueError, match=message):
        _net(tmp_path, **overrides)


@pytest.mark.slow  # itk-impact runs the whole chain on the CPU, ITK's modules load first
def test_the_field_is_the_physical_fixed_to_moving_map_on_an_oblique_anisotropic_grid(tmp_path: Path) -> None:
    # What the orchestrator and every downstream reader assume: channel-first on the fixed grid, x,y,z components in
    # millimetres, moved(p) = moving(p + d(p)). Checked against
    # a known rigid motion on a grid whose direction, spacing and axis order all differ from the identity.
    import itk

    if not hasattr(itk, "ImpactFineRegistration"):
        pytest.skip("itk-impact is not installed")

    model = _intensity_model(tmp_path)
    rng = np.random.default_rng(0)
    content = sitk.SmoothingRecursiveGaussian(sitk.GetImageFromArray(rng.random((52, 56, 60)).astype(np.float32)), 2.5)
    content = sitk.Cast(sitk.RescaleIntensity(content, 0.0, 1.0), sitk.sitkFloat32)
    content.SetSpacing((1.2, 0.9, 1.5))
    content.SetDirection(sitk.VersorTransform((0.2, 0.3, 1.0), np.deg2rad(30.0)).GetMatrix())
    fixed = sitk.Resample(
        content,
        [40, 44, 36],
        sitk.Transform(),
        sitk.sitkLinear,
        content.TransformIndexToPhysicalPoint([6, 6, 8]),
        content.GetSpacing(),
        content.GetDirection(),
    )
    motion = sitk.Euler3DTransform(
        fixed.TransformContinuousIndexToPhysicalPoint([20, 22, 18]), 0.0, 0.0, np.deg2rad(4.0), (2.0, -1.5, 2.5)
    )
    moving = sitk.Resample(content, fixed, motion.GetInverse(), sitk.sitkLinear, 0.0)  # moving(motion(p)) = content(p)
    fixed = sitk.Resample(content, fixed, sitk.Transform(), sitk.sitkLinear, 0.0)
    net = convexadam.RegistrationNet(
        models={"0": convexadam.ModelSpec(ref=model, distance="L1")},
        grid_spacing=2,
        displacement_half_width=3,
        iterations=80,
        learning_rate=1.0,
        regularization_weight=1.25,
        grid_shrink=2,
        stages=["coarse", "fine"],
    )

    def tensor_and_geometry(image: sitk.Image) -> tuple[torch.Tensor, Attribute]:
        array, geometry = convexadam.image_to_data(image)
        return torch.from_numpy(array)[None], geometry

    (f, fg), (m, mg) = tensor_and_geometry(fixed), tensor_and_geometry(moving)
    headers = [[fg], [mg], [fg], [mg]]
    field = net["Registration"](f, m, torch.ones_like(f), torch.ones_like(m), attributes=headers)[0].numpy()

    assert field.shape == (3, 36, 44, 40) and field.dtype == np.float32
    errors = []
    for k, j, i in np.ndindex(4, 4, 4):
        index = (int(8 + 8 * i), int(9 + 9 * j), int(7 + 7 * k))
        p = np.array(fixed.TransformIndexToPhysicalPoint(index))
        truth = np.array(motion.TransformPoint(p.tolist())) - p
        errors.append(np.linalg.norm(field[:, index[2], index[1], index[0]] - truth))
    assert np.mean(errors) < 0.6 and np.max(errors) < 2.0  # mm, over a motion of 3.6 mm on average


@pytest.mark.slow  # itk-impact runs the coarse stage on the CPU, ITK's modules load first
@pytest.mark.parametrize("folder", ["MIND", "TS"])
def test_a_flipped_header_moves_the_cells_of_a_network_alone(tmp_path: Path, folder: str) -> None:
    # Cells of 3 pixels leave out the last of the 40 rows, the first once the axis is flipped. MIND is compared on the
    # cells of the images as they came, as ConvexAdam's authors do: the pair read in a mirror gives the mirrored field.
    import itk

    if not hasattr(itk, "ImpactCoarseRegistration"):
        pytest.skip("itk-impact is not installed")
    (tmp_path / folder).mkdir()
    models = {"0": convexadam.ModelSpec(ref=_intensity_model(tmp_path / folder), distance="L1")}
    net = _net(tmp_path, models=models, grid_spacing=3, displacement_half_width=2, stages=["coarse"])

    def field(sign: int) -> np.ndarray:
        pair = [_ct_phantom() + 1000.0, _ct_phantom((4.0, -3.0, 5.0)) + 1000.0]
        for image in pair:
            image.SetDirection((sign, 0, 0, 0, sign, 0, 0, 0, 1))
            image.SetOrigin([sign * image.GetOrigin()[0], sign * image.GetOrigin()[1], image.GetOrigin()[2]])
        return net["Registration"]._engine.register(*pair, -1) * np.array([sign, sign, 1])[:, None, None, None]

    assert np.allclose(field(-1), field(1), atol=1e-3) is (folder == "MIND")


@pytest.mark.slow  # itk-impact runs the coarse stage on the CPU, ITK's modules load first
def test_a_pair_beyond_the_coarse_search_starts_from_the_translation_between_its_centres(tmp_path: Path) -> None:
    # The coarse search spans displacement_half_width x grid_spacing voxels each way (10 mm here): past it, the pair
    # only registers from a starting translation, which the field carries.
    import itk

    if not hasattr(itk, "ImpactCoarseRegistration"):
        pytest.skip("itk-impact is not installed")
    fixed = _ct_phantom() + 1000.0
    shift = np.array([18.0, -15.0, 21.0])
    moving = sitk.Image(fixed)
    moving.SetOrigin([float(v) for v in np.add(fixed.GetOrigin(), shift)])  # moving(p + shift) = fixed(p)
    models = {"0": convexadam.ModelSpec(ref=_intensity_model(tmp_path), distance="L1")}
    settings = {"grid_spacing": 2, "displacement_half_width": 2, "stages": ["coarse"]}

    def error(moments_init: str) -> float:
        engine = _net(tmp_path, models=models, moments_init=moments_init, **settings)["Registration"]._engine
        field = engine.register(fixed, moving, -1)
        return float(np.abs(field[:, 6:-6, 6:-6, 6:-6] - shift[:, None, None, None]).mean())

    assert error("com") < 0.5 and error("cof") < 0.5  # mm
    assert error("none") > 5.0


@pytest.mark.slow  # itk-impact runs both stages by regions on the CPU
def test_the_region_route_starts_from_the_translation_between_the_centres_too(tmp_path: Path) -> None:
    # By regions the moving twin streams from its file: its origin moves on the way, and the translation goes into
    # the dense field and the control grid written to files. A shifted pair is then the pair placed, plus the shift.
    import itk

    if not hasattr(itk, "ImpactFineRegistration") or not hasattr(
        convexadam._fine_registration_type().New(), "SetRegionSize"
    ):
        pytest.skip("itk-impact 0.2 is not installed")
    fixed = _ct_phantom() + 1000.0
    models = {"0": convexadam.ModelSpec(ref=_intensity_model(tmp_path), distance="L1")}

    def fields(shift: np.ndarray, moments_init: str) -> tuple[np.ndarray, np.ndarray]:
        case = tmp_path / moments_init
        case.mkdir()
        moving = sitk.Image(fixed)
        moving.SetOrigin([float(v) for v in np.add(fixed.GetOrigin(), shift)])
        twins = _twins(case, fixed, moving)
        engine = _net(
            tmp_path, models=models, grid_spacing=2, displacement_half_width=2, moments_init=moments_init, iterations=4
        )
        _voxelwise(engine["Registration"]._engine)
        result = engine["Registration"]._engine.refine_by_regions(*twins, None, None, -1, 16, case / "DVF.mha")
        return tuple(
            sitk.GetArrayFromImage(sitk.ReadImage(str(path))) for path in (case / "DVF.mha", result.control_grid)
        )

    shift = np.array([18.0, -15.0, 21.0])
    placed, placed_grid = fields(np.zeros(3), "none")
    shifted, shifted_grid = fields(shift, "com")

    assert np.allclose(shifted, placed + shift, atol=1e-3) and np.allclose(shifted_grid, placed_grid + shift, atol=1e-3)


@pytest.mark.slow  # itk-impact runs the coarse stage by regions on the CPU
@pytest.mark.parametrize("plane", [False, True], ids=["volume", "plane"])
@pytest.mark.parametrize(
    ("build", "fov"),
    [(_intensity_model, 1), (_box_model, 3), (_box_model, None)],
    ids=["point-wise", "3 voxels", "whole image"],
)
def test_the_coarse_stage_alone_writes_by_regions_the_field_of_the_whole_run(tmp_path: Path, build, fov, plane) -> None:
    # A preset with the coarse stage alone (ConvexAdam#coarse, #impact_mrct) runs by regions too: its field,
    # interpolated from its grid for each region the writer asks, is the whole run's, a model's regions read with
    # half its receptive field around them, a quarter of a region for a model said to see whole images.
    import itk

    if not hasattr(itk, "ImpactCoarseRegistration") or not hasattr(
        convexadam._coarse_registration_type().New(), "SetRegionSize"
    ):
        pytest.skip("itk-impact 0.2 is not installed")
    fixed, moving = _ct_phantom() + 1000.0, _ct_phantom((4.0, -3.0, 5.0)) + 1000.0
    if plane:  # a plane of it, by the same regions: the region route takes the pair's dimension
        fixed, moving = fixed[:, :, 16], (_ct_phantom((4.0, -3.0, 0.0)) + 1000.0)[:, :, 16]
    models = {"0": convexadam.ModelSpec(ref=build(tmp_path), distance="L1")}
    engine = _net(tmp_path, models=models, grid_spacing=2, displacement_half_width=2, stages=["coarse"])
    engine = engine["Registration"]._engine
    for stage_models in engine._feature_models.values():
        for model in stage_models:
            model.fov = None if fov is None else [fov]
    twins = _twins(tmp_path, fixed, moving)

    # A field named as the control grid is (an output group may be ControlGrid) keeps its own file.
    field = tmp_path / "ControlGrid.mha"
    result = engine.refine_by_regions(*twins, None, None, -1, 16, field)

    by_regions = np.moveaxis(sitk.GetArrayFromImage(sitk.ReadImage(str(field))), -1, 0)
    assert result.iterations == 0 and result.control_grid.exists() and result.control_grid != field
    assert np.allclose(by_regions, engine.register(fixed, moving, -1), atol=1e-3)


@pytest.mark.slow  # itk-impact runs both fine stages by regions on the CPU
@pytest.mark.parametrize("plane", [False, True], ids=["volume", "plane"])
def test_every_fine_stage_runs_by_regions_as_it_runs_whole(tmp_path: Path, plane: bool) -> None:
    # A chain of two fine stages refines twice by regions, the second from the first's grid, as it does whole, on a
    # volume and on a plane.
    import itk

    if not hasattr(itk, "ImpactFineRegistration") or not hasattr(
        convexadam._fine_registration_type().New(), "SetRegionSize"
    ):
        pytest.skip("itk-impact 0.2 is not installed")
    fixed, moving = _ct_phantom() + 1000.0, _ct_phantom((4.0, -3.0, 5.0)) + 1000.0
    if plane:
        fixed, moving = fixed[:, :, 16], (_ct_phantom((4.0, -3.0, 0.0)) + 1000.0)[:, :, 16]
    models = {"0": convexadam.ModelSpec(ref=_intensity_model(tmp_path), distance="L1")}
    engine = _net(tmp_path, models=models, iterations=4, stages=["fine", "fine"])["Registration"]._engine
    _voxelwise(engine)
    twins = _twins(tmp_path, fixed, moving)

    result = engine.refine_by_regions(*twins, None, None, -1, 16, tmp_path / "DVF.mha")

    by_regions = np.moveaxis(sitk.GetArrayFromImage(sitk.ReadImage(str(tmp_path / "DVF.mha"))), -1, 0)
    assert result.iterations == 2 * 3
    assert np.allclose(by_regions, engine.register(fixed, moving, -1), atol=1e-3)


@pytest.mark.slow  # itk-impact runs both stages by regions on the CPU
def test_samples_set_the_share_of_cells_every_iteration_draws_over_the_preset_s_iterations(tmp_path: Path) -> None:
    # --samples N sets the share of the similarity's points every iteration draws anew: in Static mode N over the cells
    # of the control grid, which itk-impact draws cell by cell, N on average. The iterations stay the preset's.
    import itk

    if not hasattr(itk, "ImpactFineRegistration") or not hasattr(
        convexadam._fine_registration_type().New(), "SetRegionSize"
    ):
        pytest.skip("itk-impact 0.2 is not installed")
    models = {"0": convexadam.ModelSpec(ref=_intensity_model(tmp_path), distance="L1")}
    engine = _net(tmp_path, models=models, iterations=4, stages=["fine"])["Registration"]._engine
    _voxelwise(engine)
    twins = _twins(tmp_path, _ct_phantom() + 1000.0, _ct_phantom((4.0, -3.0, 5.0)) + 1000.0)
    cells = (48 // 2) * (40 // 2) * (32 // 2)  # the phantom's voxels, one cell every grid_shrink of them
    draws, own = [], engine._draw
    engine._draw = lambda share: own(draws.append(share) or share)

    result = engine.refine_by_regions(*twins, None, None, -1, 16, tmp_path / "DVF.mha", samples=cells // 10)

    assert draws[0] == pytest.approx(0.1) and result.iterations == 3
    assert engine._voxel_sampling == 1.0  # the preset's own draw for the next run


@pytest.mark.slow  # the engine loads ITK's modules
def test_samples_refuse_a_fixed_mask_that_fills_no_cell_before_any_stage(tmp_path: Path) -> None:
    # Static mode scores the cells of the control grid half in the fixed mask: a mask of one voxel holds none, which
    # itk-impact refuses after the coarse stage as a mask with no voxel. The draw's count refuses it first, never
    # drawing among the whole grid's cells.
    import itk
    from konfai.utils.errors import ConfigError

    if not hasattr(itk, "ImpactFineRegistration") or not hasattr(
        convexadam._fine_registration_type().New(), "SetRegionSize"
    ):
        pytest.skip("itk-impact 0.2 is not installed")
    models = {"0": convexadam.ModelSpec(ref=_intensity_model(tmp_path), distance="L1")}
    engine = _net(tmp_path, models=models, iterations=2, stages=["fine"])["Registration"]._engine
    _voxelwise(engine)
    fixed = _ct_phantom() + 1000.0
    twins = _twins(tmp_path, fixed, _ct_phantom((4.0, -3.0, 5.0)) + 1000.0)
    mask = sitk.Image(fixed.GetSize(), sitk.sitkUInt8)
    mask.CopyInformation(fixed)
    mask[10, 10, 10] = 1
    fixed_mask = _twin(tmp_path, "FixedMask", mask, "uint8")

    with pytest.raises(ConfigError, match="fills no cell of the fine stage's control grid"):
        engine.refine_by_regions(*twins, fixed_mask, None, -1, 16, tmp_path / "DVF.mha", samples=10)


@pytest.mark.slow  # the engine loads ITK's modules
def test_samples_refuse_a_drawn_lncc_in_the_fixed_mask_before_the_coarse_stage(tmp_path: Path, monkeypatch) -> None:
    # The preflight leaves a case whose fixed mask the fine stage reads to the count of its cells, once read: a draw
    # an LNCC cannot score is refused there, before the coarse stage writes its files, and the engine's share is back.
    import itk

    if not hasattr(itk, "ImpactFineRegistration") or not hasattr(
        convexadam._fine_registration_type().New(), "SetRegionSize"
    ):
        pytest.skip("itk-impact 0.2 is not installed")
    models = {"0": convexadam.ModelSpec(ref=_intensity_model(tmp_path), distance="LNCC")}
    engine = _net(tmp_path, models=models, iterations=2, stages=["coarse", "fine"])["Registration"]._engine
    fixed = _ct_phantom() + 1000.0
    twins = _twins(tmp_path, fixed, _ct_phantom((4.0, -3.0, 5.0)) + 1000.0)
    fixed_mask = _twin(tmp_path, "FixedMask", sitk.Cast(fixed > 500, sitk.sitkUInt8), "uint8")
    monkeypatch.setattr(engine, "_new_coarse", lambda *args: pytest.fail("the coarse stage ran"))

    with pytest.raises(ValueError, match="LNCC"):  # 4 points among the body's cells
        engine.refine_by_regions(*twins, fixed_mask, None, -1, 16, tmp_path / "DVF.mha", samples=4)
    assert engine._voxel_sampling == 1.0


@pytest.mark.slow  # the engine loads ITK's modules
def test_boxes_whose_halo_spans_the_image_grow_to_it(tmp_path: Path) -> None:
    # A receptive field of 61 voxels: a box of 16 already reads a 40^3 image whole, which one box then reads once; on
    # a large image a larger box would read more, and the boxes keep their side.
    models = {"0": convexadam.ModelSpec(ref=_intensity_model(tmp_path), distance="L1")}
    engine = _net(tmp_path, models=models, iterations=4, stages=["fine"])["Registration"]._engine
    for model in engine._feature_models["fine"]:
        model.fov = [61]
    assert engine.fitting_region("fine", 16, [40, 36, 44]) == 44
    assert engine.fitting_region("fine", 16, [400, 400, 400]) == 16
    # Boxes of 16 read 62 voxels an axis at most, as boxes of 32 do, cut at the image; a box of 64 reads all 64.
    assert engine.fitting_region("fine", 16, [64, 64, 64]) == 32


def test_a_fine_box_grows_only_as_its_cells_are_laid() -> None:
    # 40 voxels an axis, cells of 5, a halo of 8: a box of 16 is laid as 3 cells (15 voxels) and reads 31; one of 24
    # would be laid as 5 cells (25) and read 33, past the budget of the box asked for.
    engine = SimpleNamespace(_grid_shrink=5, region_halo=lambda stage, side: 8)
    assert convexadam.ConvexAdamEngine.fitting_region(engine, "fine", 16, [40, 40, 40]) == 16
    # 53 voxels, cells of 8 from the first: a box of 24 is laid as [0, 24) and [24, 53), whose second reads 37 voxels
    # with its halo, past the 32 of a box of 16.
    engine = SimpleNamespace(_grid_shrink=8, region_halo=lambda stage, side: 8)
    assert convexadam.ConvexAdamEngine.fitting_region(engine, "fine", 16, [53, 53, 53]) == 16


def test_a_coarse_box_is_the_whole_cells_its_side_holds() -> None:
    # 24 voxels an axis, cells of 6, a halo of 8: a box of 16 holds 2 cells (12 voxels) and reads 20; one of 24 holds
    # the image and reads it whole, 24, past the budget of the box asked for.
    engine = SimpleNamespace(_grid_spacing=6, region_halo=lambda stage, side: 8)
    assert convexadam.ConvexAdamEngine.fitting_region(engine, "coarse", 16, [24, 24, 24]) == 16


@pytest.mark.gpu
def test_the_region_route_keeps_its_pooled_maps_on_a_device_that_holds_them(tmp_path: Path) -> None:
    # Maps of a few kilobytes stay on the device, whatever the installed itk-impact reads of the device's memory.
    import itk

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    if not hasattr(itk, "ImpactFineRegistration") or not hasattr(
        convexadam._fine_registration_type().New(), "SetRegionSize"
    ):
        pytest.skip("itk-impact 0.2 is not installed")
    models = {"0": convexadam.ModelSpec(ref=_intensity_model(tmp_path), distance="L1")}
    engine = _net(tmp_path, models=models, iterations=4, stages=["fine"])["Registration"]._engine
    _voxelwise(engine)
    twins = _twins(tmp_path, _ct_phantom() + 1000.0, _ct_phantom((4.0, -3.0, 5.0)) + 1000.0)

    result = engine.refine_by_regions(*twins, None, None, 0, 16, tmp_path / "DVF.mha")

    assert result.resident
