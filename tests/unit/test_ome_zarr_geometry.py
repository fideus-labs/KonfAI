# SPDX-License-Identifier: Apache-2.0
"""Physical positions survive standard OME-Zarr metadata, including patches and pyramid levels."""

from pathlib import Path

import numpy as np
import pytest
from konfai.utils.dataset import Attribute, Dataset, ome_zarr_attributes
from konfai.utils.errors import DatasetManagerError
from konfai.utils.ome_zarr import get_ome_zarr_info, read_ome_zarr_data_slice, write_ome_zarr

nz = pytest.importorskip("ngff_zarr")
sitk = pytest.importorskip("SimpleITK")
zarr = pytest.importorskip("zarr")


@pytest.mark.parametrize("angle,flip", [(0.37, False), (0.37, True), (0.0, False)])
@pytest.mark.parametrize("dimension", [2, 3])
def test_standard_geometry_maps_voxels_patches_and_levels(
    tmp_path: Path, angle: float, flip: bool, dimension: int
) -> None:
    direction = np.eye(dimension)
    direction[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    if flip:
        direction[:, 0] *= -1
    spacing = np.array([0.7, 1.3, 2.1][:dimension])
    origin = np.array([17.0, -21.0, 33.0][:dimension])
    shape = (1,) + (8,) * dimension
    pixels = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    attributes = Attribute()
    attributes["Direction"] = direction.ravel()
    attributes["Origin"] = origin
    attributes["Spacing"] = spacing
    attributes["PatientID"] = "procedural"
    path = tmp_path / "case" / "image.ome.zarr"
    path.parent.mkdir()
    write_ome_zarr(path, pixels, spacing=spacing, origin=origin, attributes=attributes, scale_factors=[2])
    from ngff_zarr.validate import validate

    validate(dict(zarr.open_group(str(path), mode="r").attrs), version="0.6")
    multiscales = nz.from_ngff_zarr(str(path))
    private = multiscales.root_attributes["konfai"]["attributes"]
    assert list(private) == ["PatientID_0"]
    world = next(s for s in multiscales.metadata.coordinateSystems if s.name == "world")
    assert all(a.orientation is not None for a in world.axes if a.type == "space")
    transformation = multiscales.metadata.coordinateTransformations[0]
    assert transformation.transformations[0].type == ("affine" if flip else "rotation")
    # A reader independent of KonfAI applies the stored mapping to the point the dataset's scale and translation
    # give, and a scale/translation reader stops there with the exact origin and spacing.
    assert multiscales.images[0].translation == dict(zip(["c", *"zyx"[-dimension:]], [0.0, *origin[::-1]], strict=True))
    wasm = nz.ngff_transform_to_itk_transform(transformation, list(multiscales.images[0].dims))[0]
    matrix = np.asarray(wasm.parameters[: dimension**2]).reshape(dimension, dimension)
    offset = np.asarray(wasm.parameters[dimension**2 :])
    original = sitk.Image([8] * dimension, sitk.sitkUInt16)
    original.SetSpacing(spacing.tolist())
    original.SetOrigin(origin.tolist())
    original.SetDirection(direction.ravel().tolist())
    index = [2] * dimension
    np.testing.assert_allclose(
        matrix @ (spacing * index + origin) + offset, original.TransformIndexToPhysicalPoint(index)
    )
    data, patch = Dataset(str(tmp_path), "omezarr").read_data_slice(
        "image", "case", (slice(None),) + (slice(2, 6),) * dimension
    )
    np.testing.assert_array_equal(data, pixels[(slice(None),) + (slice(2, 6),) * dimension])
    np.testing.assert_allclose(patch.get_np_array("Origin"), original.TransformIndexToPhysicalPoint(index))
    coarse = ome_zarr_attributes(get_ome_zarr_info(path, 1))
    np.testing.assert_allclose(
        coarse.get_np_array("Origin"), original.TransformContinuousIndexToPhysicalPoint([0.5] * dimension)
    )
    np.testing.assert_allclose(coarse.get_np_array("Direction"), direction.ravel(), atol=1e-14)
    np.testing.assert_allclose(coarse.get_np_array("Spacing"), 2 * spacing)


def test_private_geometry_is_refused_instead_of_silently_lost(tmp_path: Path) -> None:
    image = nz.to_ngff_image(np.zeros((4, 4), np.uint8), dims=["y", "x"])
    multiscales = nz.to_multiscales(image, scale_factors=[])
    multiscales.root_attributes = {"konfai": {"attributes": {"Direction_0": "0 -1 1 0"}}}
    nz.to_ngff_zarr(str(tmp_path), multiscales, version="0.5")
    with pytest.raises(DatasetManagerError, match="private KonfAI"):
        get_ome_zarr_info(tmp_path)


def test_a_time_series_is_read_at_the_time_point_named_and_refused_when_none_is(tmp_path: Path) -> None:
    series = np.arange(120, dtype=np.uint8).reshape(2, 3, 4, 5)
    image = nz.to_ngff_image(series, dims=["t", "z", "y", "x"])
    nz.to_ngff_zarr(str(tmp_path), nz.to_multiscales(image, scale_factors=[]), version="0.5")
    with pytest.raises(DatasetManagerError, match="2 time points"):
        read_ome_zarr_data_slice(tmp_path, (slice(None),) * 4)
    np.testing.assert_array_equal(read_ome_zarr_data_slice(tmp_path, (slice(None),) * 4, timepoint=1)[0], series[1:])


def test_the_geometry_stack_beneath_the_grid_survives_a_store(tmp_path: Path) -> None:
    """A ``Padding(apply_inverse=True)`` pushes the padded origin over the volume's and its inverse pops it back:
    the rung beneath the grid must outlive an OME-Zarr ``Save`` for a cache hit to undo the pad."""
    import torch
    from konfai.data.transform import Padding

    attributes = Attribute()
    attributes["Origin"] = [10.0, 20.0, 30.0]
    attributes["Spacing"] = [1.0, 1.0, 1.0]
    attributes["Direction"] = np.eye(3).ravel()
    padding = Padding(padding=[2, 0, 0, 0, 0, 0])
    padded = padding("case", torch.zeros((1, 4, 4, 4)), attributes)
    np.testing.assert_array_equal(attributes.get_np_array("Origin"), [8.0, 20.0, 30.0])
    Dataset(str(tmp_path), "omezarr").write("CT", "case", padded.numpy(), attributes)

    assert list(get_ome_zarr_info(tmp_path / "case" / "CT.ome.zarr")["attributes"]) == ["Origin_0"]
    _shape, read = Dataset(str(tmp_path), "omezarr").get_infos("CT", "case")
    assert [key for key in dict.keys(read) if key.startswith("Origin")] == ["Origin_0", "Origin_1"]
    padding.inverse("case", padded, read)
    np.testing.assert_array_equal(read.get_np_array("Origin"), [10.0, 20.0, 30.0])


def test_mixed_units_with_a_rotation_keep_physical_positions(tmp_path: Path) -> None:
    attributes = Attribute()
    attributes["Direction"] = [0, -1, 0, 1, 0, 0, 0, 0, 1]
    attributes["OMEUnits"] = "micrometer millimeter micrometer"
    write_ome_zarr(
        tmp_path, np.zeros((1, 4, 4, 4), np.uint8), spacing=[0.02, 0.03, 0.04], origin=[3, 5, 7], attributes=attributes
    )
    geometry = ome_zarr_attributes(get_ome_zarr_info(tmp_path))
    np.testing.assert_allclose(geometry.get_np_array("Origin"), [3, 5, 7])
    np.testing.assert_allclose(geometry.get_np_array("Spacing"), [0.02, 0.03, 0.04])
    np.testing.assert_allclose(geometry.get_np_array("Direction"), attributes.get_np_array("Direction"))


def test_rfc4_ras_frame_is_converted_to_itk_lps(tmp_path: Path) -> None:
    from ngff_zarr.rfc4 import RAS

    image = nz.to_ngff_image(
        np.zeros((4, 4, 4), np.uint8),
        dims=["z", "y", "x"],
        translation={"x": 3.0, "y": 5.0, "z": 7.0},
    )
    image.axes_orientations = RAS
    nz.to_ngff_zarr(str(tmp_path), nz.to_multiscales(image, scale_factors=[]), version="0.6")
    attributes = ome_zarr_attributes(get_ome_zarr_info(tmp_path))
    np.testing.assert_array_equal(attributes.get_np_array("Origin"), [-3, -5, 7])
    np.testing.assert_array_equal(attributes.get_np_array("Direction"), np.diag([-1, -1, 1]).ravel())


def test_a_non_lps_orientation_reads_as_identity(tmp_path: Path) -> None:
    """A rodent atlas axis (dorsal-to-ventral) has no LPS direction: ngff-zarr says identity, not a crash."""
    from ngff_zarr.rfc4 import AnatomicalOrientation, AnatomicalOrientationValues

    image = nz.to_ngff_image(np.zeros((4, 4, 4), np.uint8), dims=["z", "y", "x"])
    image.axes_orientations = {
        "x": AnatomicalOrientation(value=AnatomicalOrientationValues.left_to_right),
        "y": AnatomicalOrientation(value=AnatomicalOrientationValues.dorsal_to_ventral),
        "z": AnatomicalOrientation(value=AnatomicalOrientationValues.anterior_to_posterior),
    }
    nz.to_ngff_zarr(str(tmp_path), nz.to_multiscales(image, scale_factors=[]), version="0.6")
    attributes = ome_zarr_attributes(get_ome_zarr_info(tmp_path))
    np.testing.assert_array_equal(attributes.get_np_array("Direction"), np.eye(3).ravel())


def test_multiple_physical_mappings_are_not_silently_selected(tmp_path: Path) -> None:
    import dataclasses

    from ngff_zarr.v06.zarr_metadata import CoordinateSystemIdentifier, Translation

    multiscales = nz.to_multiscales(nz.to_ngff_image(np.zeros((4, 4), np.uint8), dims=["y", "x"]), scale_factors=[])
    intrinsic = multiscales.metadata.intrinsic_coordinate_system
    world = dataclasses.replace(intrinsic, name="world")
    multiscales.metadata.coordinateSystems.append(world)
    multiscales.metadata.coordinateTransformations = [
        Translation(
            input=CoordinateSystemIdentifier(name=intrinsic.name),
            output=CoordinateSystemIdentifier(name=world.name),
            translation=[0, x],
            name=f"alternative_{x}",
        )
        for x in (0, 1)
    ]
    nz.to_ngff_zarr(str(tmp_path), multiscales, version="0.6")
    with pytest.raises(DatasetManagerError, match="unambiguous"):
        get_ome_zarr_info(tmp_path)


def test_a_small_field_rotation_is_not_discarded_as_identity(tmp_path: Path) -> None:
    angle = 1e-8
    direction = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    attributes = Attribute()
    attributes["Direction"] = direction.ravel()
    write_ome_zarr(tmp_path, np.zeros((2, 4, 4), np.float32), attributes=attributes, displacement_field=True)
    geometry = get_ome_zarr_info(tmp_path)["standard_geometry"]
    np.testing.assert_allclose(geometry["Direction"], direction.ravel(), atol=1e-20, rtol=1e-14)


def test_an_oblique_grid_reads_back_the_numbers_it_was_written_with(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    for case in range(12):
        turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        stated = {
            "Origin": rng.uniform(-400, 400, 3),
            "Spacing": rng.uniform(0.3, 5, 3),
            "Direction": (turn * np.sign(np.linalg.det(turn))).ravel(),
        }
        attributes = Attribute()
        for key, value in stated.items():
            attributes[key] = value
        store = tmp_path / f"{case}.ome.zarr"
        write_ome_zarr(
            store,
            np.zeros((1, 8, 8, 8), np.float32),
            spacing=stated["Spacing"],
            origin=stated["Origin"],
            attributes=attributes,
            scale_factors=[2],
        )
        geometry = get_ome_zarr_info(store)["standard_geometry"]
        for key, value in stated.items():
            np.testing.assert_array_equal(geometry[key], value)
        # the coarser level starts half a voxel further along the turned axes
        coarse = get_ome_zarr_info(store, 1)["standard_geometry"]
        step = stated["Direction"].reshape(3, 3) @ (stated["Spacing"] / 2)
        np.testing.assert_allclose(coarse["Origin"], stated["Origin"] + step, rtol=0, atol=1e-10)
        np.testing.assert_array_equal(coarse["Spacing"], stated["Spacing"] * 2)


def test_a_nonlinear_image_mapping_is_not_silently_ignored(tmp_path: Path) -> None:
    import dataclasses

    from ngff_zarr.v06.zarr_metadata import CoordinateSystemIdentifier, Displacements

    multiscales = nz.to_multiscales(nz.to_ngff_image(np.zeros((4, 4), np.uint8), dims=["y", "x"]), scale_factors=[])
    intrinsic = multiscales.metadata.intrinsic_coordinate_system
    multiscales.metadata.coordinateSystems.append(dataclasses.replace(intrinsic, name="world"))
    multiscales.metadata.coordinateTransformations = [
        Displacements(
            input=CoordinateSystemIdentifier(name=intrinsic.name),
            output=CoordinateSystemIdentifier(name="world"),
            path="field",
            interpolation="linear",
        )
    ]
    nz.to_ngff_zarr(str(tmp_path), multiscales, version="0.6")
    with pytest.raises(DatasetManagerError, match="nonlinear"):
        get_ome_zarr_info(tmp_path)


def test_standard_geometry_ignores_private_axis_and_unit_hints(tmp_path: Path) -> None:
    image = nz.to_ngff_image(
        np.zeros((4, 4), np.uint8), dims=["y", "x"], scale={"y": 2, "x": 3}, translation={"y": 5, "x": 7}
    )
    multiscales = nz.to_multiscales(image, scale_factors=[])
    multiscales.root_attributes = {"konfai": {"attributes": {"OMEAxes_0": "y x", "OMEUnits_0": "meter meter"}}}
    nz.to_ngff_zarr(str(tmp_path), multiscales, version="0.5")
    geometry = get_ome_zarr_info(tmp_path)["standard_geometry"]
    np.testing.assert_array_equal(geometry["Origin"], [7, 5])
    np.testing.assert_array_equal(geometry["Spacing"], [3, 2])
