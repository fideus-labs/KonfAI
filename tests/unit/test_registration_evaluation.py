# Copyright (c) 2025 Valentin Boussot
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

"""What a registration's evaluation reads off its transform: landmarks pushed through it (``TransformPoints``) and the
Jacobian of a field (``JacobianFolding``, ``JacobianMin``, ``JacobianLogStd``), against SimpleITK and exact maps."""

from pathlib import Path

import numpy as np
import pytest
import torch

sitk = pytest.importorskip("SimpleITK")

from konfai.data.patching import DatasetPatch  # noqa: E402
from konfai.data.transform import TransformPoints  # noqa: E402
from konfai.metric.measure import JacobianFolding, JacobianLogStd, JacobianMin  # noqa: E402
from konfai.utils.dataset import Attribute, Dataset, image_to_data  # noqa: E402

_JACOBIANS = (("folded_fraction", JacobianFolding), ("min", JacobianMin), ("sd_log", JacobianLogStd))


def _oblique_field(values: np.ndarray) -> "sitk.Image":
    field = sitk.GetImageFromArray(values, isVector=True)
    field.SetSpacing((1.5, 2.0, 2.5))
    field.SetOrigin((-4.0, 3.0, 10.0))
    field.SetDirection(sitk.VersorTransform((0.2, 0.3, 0.9), 0.4).GetMatrix())
    return field


def _store(root: Path, form: str, transform: "sitk.Transform", image: "sitk.Image | None" = None) -> Dataset:
    """``transform`` stored as case P000 of group Reg, in ``form``: the dataset that reads it back."""
    case = root / "P000"
    case.mkdir(parents=True)
    if form == "h5":
        sitk.WriteTransform(transform, str(case / "Reg.h5"))
        return Dataset(str(root), "itktransform")
    if form == "omezarr":
        dataset = Dataset(str(root), "omezarr")
        dataset.write("Reg", "P000", transform)
        return dataset
    if form == "itk.txt":
        sitk.WriteTransform(transform, str(case / "Reg.itk.txt"))
        return Dataset(str(root), "mha")
    sitk.WriteImage(image, str(case / "Reg.mha"), useCompression=form == "compressed.mha")
    return Dataset(str(root), "mha")


def _push(dataset: Dataset, points: np.ndarray, invert: bool = False) -> np.ndarray:
    stage = TransformPoints({"Reg": invert})
    stage.set_datasets([dataset])
    return stage("P000", torch.from_numpy(points), Attribute()).numpy()


@pytest.mark.parametrize("form", ["h5", "mha", "compressed.mha", "omezarr"])
def test_points_move_as_through_the_whole_field(tmp_path: Path, form: str) -> None:
    """Points move through a field read around them alone (sliced off it read once, when compressed) exactly as
    through the whole field in SimpleITK: inside, at the faces, between a face and the half voxel past it, and
    outside, on an oblique grid. A field written as a vector image is one too, read as a transform."""
    rng = np.random.default_rng(1)
    field = _oblique_field(rng.normal(0.0, 3.0, (9, 7, 6, 3)))
    whole = sitk.DisplacementFieldTransform(sitk.Image(field))
    extent = np.array(field.GetSize())
    indices = np.concatenate([rng.uniform(-0.5, extent - 0.5, (40, 3)), [[0, 0, 0], extent - 1, [-0.4, 3, 2.7]]])
    indices = np.concatenate([indices, [[-0.6, 1, 1], [2, 3, extent[2] - 0.45], [-3.0, -2.0, 40.0]]])
    points = np.array([field.TransformContinuousIndexToPhysicalPoint(index.tolist()) for index in indices])
    expected = np.array([whole.TransformPoint(point.tolist()) for point in points])

    dataset = _store(tmp_path / "store", form, sitk.DisplacementFieldTransform(sitk.Image(field)), field)

    np.testing.assert_allclose(_push(dataset, points), expected, atol=1e-5)


def test_points_move_through_a_2d_affine_and_keep_their_z(tmp_path: Path) -> None:
    """A 2-D map moves x and y, where a 2-D image's landmarks sit, and leaves z; inverted, it brings them back."""
    affine = sitk.AffineTransform(2)
    affine.SetMatrix((0.98, -0.12, 0.10, 1.03))
    affine.SetTranslation((2.5, -1.5))
    affine.SetCenter((40.0, 30.0))
    points = np.array([[10.0, 20.0, 0.0], [-4.0, 8.0, 0.0], [33.0, 5.0, 0.0]])
    dataset = _store(tmp_path / "store", "itk.txt", affine)

    moved = _push(dataset, points)

    np.testing.assert_allclose(moved[:, :2], [affine.TransformPoint(point[:2].tolist()) for point in points])
    np.testing.assert_array_equal(moved[:, 2], points[:, 2])
    np.testing.assert_allclose(_push(dataset, moved, invert=True), points, atol=1e-9)


def _jacobian(field: "sitk.Image") -> dict[str, float]:
    data, attributes = image_to_data(field)
    tensor = torch.from_numpy(data)[None]
    return {
        name: float(criterion()(tensor, attributes=[[]], output_attributes=[attributes]))
        for name, criterion in _JACOBIANS
    }


@pytest.mark.parametrize("gradient", [np.diag([0.2, -0.1, 0.3]), np.diag([-1.5, 0.0, 0.0])])
def test_jacobian_of_a_linear_map_is_its_determinant_everywhere(gradient: np.ndarray) -> None:
    """u(x) = G x on an oblique, anisotropic grid: det(I + G) at every voxel, folded wherever it is negative.
    Differences are exact on a linear field, so any slip in the spacing or direction shows."""
    grid = _oblique_field(np.zeros((6, 5, 4, 3)))
    points = np.array(
        [[grid.TransformIndexToPhysicalPoint((x, y, z)) for x in range(4)] for z in range(6) for y in range(5)]
    )

    statistics = _jacobian(_oblique_field((points @ gradient.T).reshape(6, 5, 4, 3)))

    determinant = np.linalg.det(np.eye(3) + gradient)
    assert statistics["min"] == pytest.approx(determinant)
    assert statistics["folded_fraction"] == (1.0 if determinant <= 0 else 0.0)
    assert statistics["sd_log"] == pytest.approx(0.0, abs=1e-6)


def test_jacobian_of_a_2d_linear_map_is_its_determinant() -> None:
    """A 2-D field is measured as a plane one voxel thick: the determinant is the plane's."""
    gradient = np.array([[0.3, 0.1], [-0.2, -0.4]])
    grid = sitk.Image([5, 4], sitk.sitkFloat32)
    grid.SetSpacing((1.5, 0.8))
    grid.SetDirection(sitk.Euler2DTransform((0.0, 0.0), 0.5).GetMatrix())
    points = np.array([[grid.TransformIndexToPhysicalPoint((x, y)) for x in range(5)] for y in range(4)])
    field = sitk.GetImageFromArray(points @ gradient.T, isVector=True)
    field.CopyInformation(grid)

    assert _jacobian(field)["min"] == pytest.approx(np.linalg.det(np.eye(2) + gradient))
    data, attributes = image_to_data(field)  # its third axis, one voxel thick, has no border for a margin to leave out
    bordered = JacobianLogStd(margin=1)(torch.from_numpy(data)[None], attributes=[[]], output_attributes=[attributes])
    assert float(bordered) == pytest.approx(0.0, abs=1e-6)


def test_jacobian_of_patches_read_with_a_halo_is_the_whole_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    """Disjoint patches read with one voxel of halo, as the evaluator hands them under a memory budget, combine to
    the statistics of the field read whole; so do slabs of one plane within a read."""
    field = _oblique_field(np.random.default_rng(2).normal(0.0, 1.5, (7, 6, 5, 3)))
    whole = _jacobian(field)
    data, attributes = image_to_data(field)
    tensor = torch.from_numpy(data)[None]
    patch = DatasetPatch(patch_size=[3, 4, 2], overlap=0)
    patch.pad_to_patch = False
    patch.halo = 1
    patch.load(list(data.shape[1:]), 0)
    monkeypatch.setattr("konfai.utils.ITK.FIELD_SLAB_VOXELS", 1)

    streamed = {}
    for name, criterion in _JACOBIANS:
        metric = criterion()
        states = [
            metric.partial_metric(
                tensor[(..., *patch.read_slices(0, index, data.shape))],
                core=patch.core_in_read(0, index),
                output_attributes=[attributes],
            )
            for index in range(patch.get_size(0))
        ]
        streamed[name] = float(metric.combine_metric(states))

    assert patch.get_size(0) > 1 and streamed == pytest.approx(whole)
    assert 0 < whole["folded_fraction"] < 1


def test_a_field_evaluated_under_a_budget_is_never_held_whole(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An evaluation whose budget cannot hold the field streams it: every patch the criteria see is smaller than the
    field, and the statistics are the whole field's."""
    from konfai import api
    from konfai.metric.measure import regression

    field = _oblique_field(np.random.default_rng(3).normal(0.0, 1.5, (16, 12, 10, 3)))
    _store(tmp_path / "store", "h5", sitk.DisplacementFieldTransform(sitk.Image(field)))
    seen: list[tuple[int, ...]] = []
    original = regression._JacobianStatistic.partial_metric
    monkeypatch.setattr(
        regression._JacobianStatistic,
        "partial_metric",
        lambda self, output, *a, **k: seen.append(tuple(output.shape)) or original(self, output, *a, **k),
    )

    result = api.evaluate(
        "jacobian",
        [f"{tmp_path / 'store'}:itktransform"],
        {"Reg": {"None": [criterion() for _, criterion in _JACOBIANS]}},
        dataset_options={"memory_budget": "20480b"},
        cpu=1,
        quiet=True,
        overwrite=True,
        evaluations_dir=tmp_path / "Evaluations",
    )

    assert len(seen) > 1 and all(shape[2:] < (16, 12, 10) and shape[:2] == (1, 3) for shape in seen)
    whole = _jacobian(field)
    for name, criterion in _JACOBIANS:
        got = result.metrics["TRAIN"]["case"][f"Reg:None:{criterion.__name__}"]["P000"]
        assert got == pytest.approx(whole[name], rel=1e-5), name


def _patches(metric, tensor: torch.Tensor, attributes: Attribute, *masks: torch.Tensor) -> float:
    """``metric`` over disjoint patches read with its halo, as the evaluator hands them under a memory budget."""
    patch = DatasetPatch(patch_size=[3, 4, 2], overlap=0)
    patch.pad_to_patch = False
    patch.halo = metric.halo
    patch.load(list(tensor.shape[2:]), 0)
    assert patch.get_size(0) > 1
    states = []
    for index in range(patch.get_size(0)):
        read = (..., *patch.read_slices(0, index, tensor.shape[1:]))
        core = patch.core_in_read(0, index)
        states.append(
            metric.partial_metric(tensor[read], *(m[read] for m in masks), core=core, output_attributes=[attributes])
        )
    return float(metric.combine_metric(states))


def test_a_jacobian_statistic_is_over_the_voxels_of_its_masks() -> None:
    """A target is a mask on the field's grid: each statistic is the determinant's inside every mask given, whole
    and by patches; NaN in a mask that holds no voxel. A target that is no mask of that grid is refused."""
    from konfai.utils.errors import MeasureError
    from konfai.utils.ITK import field_jacobian_determinant

    rng = np.random.default_rng(6)
    data, attributes = image_to_data(_oblique_field(rng.normal(0.0, 1.5, (7, 6, 5, 3))))
    tensor = torch.from_numpy(data)[None]
    masks = [torch.from_numpy(rng.random((1, 1, 7, 6, 5)) < share) for share in (0.6, 0.8)]
    spacing = attributes.get_np_array("Spacing").astype(np.float64)
    to_index = np.linalg.inv(attributes.get_np_array("Direction").astype(np.float64).reshape(3, 3) @ np.diag(spacing))
    inside = field_jacobian_determinant(data.astype(np.float64), to_index)[(masks[0] & masks[1])[0, 0].numpy()]
    expected = {
        "folded_fraction": float((inside <= 0).mean()),
        "min": float(inside.min()),
        "sd_log": float(np.log(np.clip(inside, 1e-9, 1e9)).std()),
    }

    for name, criterion in _JACOBIANS:
        whole = float(criterion()(tensor, *masks, attributes=[[], []], output_attributes=[attributes]))
        assert whole == pytest.approx(expected[name]), name
        assert _patches(criterion(), tensor, attributes, *masks) == pytest.approx(whole), name
        empty = criterion()(tensor, torch.zeros_like(masks[0]), attributes=[[]], output_attributes=[attributes])
        assert np.isnan(float(empty)), name
    assert 0 < expected["folded_fraction"] < 1
    # the field itself, a mask of as many voxels on other axes, and one plane that would broadcast onto a whole mask
    for others in ([tensor], [masks[0].permute(0, 1, 4, 3, 2)], [masks[0], masks[1][:, :, :1]]):
        with pytest.raises(MeasureError, match="reads its targets as masks"):
            JacobianMin()(tensor, *others, attributes=[[]] * len(others), output_attributes=[attributes])


def test_sdlogj_is_learn2reg_s_with_its_offset_and_margin() -> None:
    """``offset: 3, margin: 2`` is the SDlogJ of Learn2Reg's evaluation, written here as it computes it (a field in
    voxels, central differences correlated over the volume, 2 voxels cut at each face, 3 added to the determinant),
    whole and by patches read with 2 voxels of halo."""
    from scipy.ndimage import correlate

    rng = np.random.default_rng(7)
    values = rng.normal(0.0, 0.6, (9, 8, 7, 3))
    field = sitk.GetImageFromArray(values, isVector=True)  # unit spacing, the identity: millimetres are voxels
    data, attributes = image_to_data(field)
    tensor = torch.from_numpy(data)[None]
    # Learn2Reg's own: component c of the displacement along array axis c, so (z, y, x) here
    u = values.transpose(3, 0, 1, 2)[::-1]
    kernels = [np.array([-0.5, 0.0, 0.5]).reshape(shape) for shape in ((3, 1, 1), (1, 3, 1), (1, 1, 3))]
    j = np.stack(
        [np.stack([correlate(u[c], kernel, mode="constant", cval=0.0) for c in range(3)]) for kernel in kernels]
    )
    j = (j + np.eye(3).reshape(3, 3, 1, 1, 1))[:, :, 2:-2, 2:-2, 2:-2]
    determinant = (
        j[0, 0] * (j[1, 1] * j[2, 2] - j[1, 2] * j[2, 1])
        - j[1, 0] * (j[0, 1] * j[2, 2] - j[0, 2] * j[2, 1])
        + j[2, 0] * (j[0, 1] * j[1, 2] - j[0, 2] * j[1, 1])
    )
    expected = float(np.log((determinant + 3).clip(1e-9, 1e9)).std())

    metric = JacobianLogStd(offset=3, margin=2)
    assert float(metric(tensor, attributes=[[]], output_attributes=[attributes])) == pytest.approx(expected)
    assert metric.halo == 2 and _patches(metric, tensor, attributes) == pytest.approx(expected)
    assert float(JacobianLogStd()(tensor, attributes=[[]], output_attributes=[attributes])) != pytest.approx(expected)
    # a field no thicker than twice the margin has no log, read whole or by patches
    thin = tensor[:, :, :4]
    assert np.isnan(float(metric(thin, attributes=[[]], output_attributes=[attributes])))
    assert np.isnan(_patches(metric, thin, attributes))


def test_a_masked_jacobian_is_evaluated_under_a_budget(tmp_path: Path) -> None:
    """An evaluation names the mask as the target of a field's statistics: streamed under a budget, the mask's
    patches read with the field's halo, they are the statistics of the field read whole."""
    from konfai import api

    rng = np.random.default_rng(8)
    field = _oblique_field(rng.normal(0.0, 1.5, (16, 12, 10, 3)))
    mask = sitk.GetImageFromArray((rng.random((16, 12, 10)) < 0.7).astype(np.uint8))
    mask.CopyInformation(field)
    (tmp_path / "Raw" / "P000").mkdir(parents=True)
    sitk.WriteImage(field, str(tmp_path / "Raw" / "P000" / "DVF.mha"))
    sitk.WriteImage(mask, str(tmp_path / "Raw" / "P000" / "MASK.mha"))
    data, attributes = image_to_data(field)
    tensor, inside = torch.from_numpy(data)[None], torch.from_numpy(sitk.GetArrayFromImage(mask))[None, None]
    criteria = {"JacobianFolding": JacobianFolding, "JacobianLogStd": lambda: JacobianLogStd(offset=3, margin=2)}

    result = api.evaluate(
        "masked",
        [f"{tmp_path / 'Raw'}:mha"],
        {"DVF": {"MASK": [make() for make in criteria.values()]}},
        dataset_options={"memory_budget": "20480b"},
        cpu=1,
        quiet=True,
        overwrite=True,
        evaluations_dir=tmp_path / "Evaluations",
    )

    for name, make in criteria.items():
        whole = float(make()(tensor, inside, attributes=[[]], output_attributes=[attributes]))
        assert result.metrics["TRAIN"]["case"][f"DVF:MASK:{name}"]["P000"] == pytest.approx(whole, rel=1e-5), name


def test_a_compressed_field_is_read_by_regions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A compressed MetaImage decoded the whole volume for every region asked of it (300 landmarks, 300 whole
    decodes): it is read through its uncompressed twin, so the landmarks read regions."""
    field = _oblique_field(np.random.default_rng(4).normal(0.0, 1.0, (7, 6, 5, 3)))
    dataset = _store(tmp_path / "store", "compressed.mha", sitk.Transform(), field)
    reads: list[str] = []
    for name in ("read_data", "read_data_slice"):
        original = getattr(Dataset, name)
        monkeypatch.setattr(
            Dataset, name, lambda self, *a, _read=original, _name=name: reads.append(_name) or _read(self, *a)
        )
    _push(dataset, np.random.default_rng(5).uniform(-5.0, 15.0, (20, 3)))

    assert reads and set(reads) == {"read_data_slice"}


def test_a_jacobian_of_an_affine_is_refused() -> None:
    """An affine's parameters are not a field: the criterion says what it measures rather than score them."""
    from konfai.utils.errors import MeasureError

    with pytest.raises(MeasureError, match="displacement field"):
        JacobianMin()(torch.zeros(1, 1, 12, dtype=torch.float64), attributes=[[]], output_attributes=[Attribute()])


def test_a_resample_reads_a_field_image_as_a_field(tmp_path: Path) -> None:
    """A displacement field written as a vector image, named under ``transforms:``, is the field SimpleITK applies:
    read as a transform, an image with one component per axis can be nothing else."""
    from konfai import api
    from konfai.data.transform import Resample, Write

    z, y, x = np.mgrid[0:12, 0:14, 0:16].astype(np.float64)
    moving = sitk.GetImageFromArray((np.sin(x / 3) * np.cos(y / 4) * 50 + z).astype(np.float32))
    moving.SetSpacing((1.1, 0.9, 1.4))
    field = sitk.GetImageFromArray(
        np.stack([np.sin(y / 5), 0.8 * np.cos(x / 6), 0.5 * np.sin(z / 4)], -1), isVector=True
    )
    field.CopyInformation(moving)
    case = tmp_path / "Dataset" / "P000"
    case.mkdir(parents=True)
    sitk.WriteImage(moving, str(case / "Moving.mha"))
    sitk.WriteImage(field, str(case / "Reg.mha"))
    stage = Resample(reference="{case}", reference_group="Moving", transforms={"Reg": False}, interpolation="linear")

    api.transform(
        "field_image",
        [f"{tmp_path / 'Dataset'}:mha"],
        {"Moving": {"Moved": [stage, Write(dataset=f"{tmp_path / 'Out'}:mha")]}},
        cpu=1,
        quiet=True,
        overwrite=True,
        transforms_dir=tmp_path / "Workspaces",
    )

    got = sitk.GetArrayFromImage(sitk.ReadImage(str(next((tmp_path / "Out").rglob("Moved.mha")))))
    want = sitk.Resample(moving, moving, sitk.DisplacementFieldTransform(sitk.Image(field)), sitk.sitkLinear, 0.0)
    np.testing.assert_allclose(got, sitk.GetArrayFromImage(want), atol=1e-3)
