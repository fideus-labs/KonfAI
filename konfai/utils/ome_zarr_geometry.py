# SPDX-License-Identifier: Apache-2.0
"""Map RFC-5 coordinate systems to KonfAI's ITK geometry, without reading pixels."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from konfai.utils.errors import DatasetManagerError


def private_record(attributes: dict[str, Any] | None) -> dict[str, Any]:
    """What the ``konfai`` root attribute stores: every record but the latest rung of the geometry stack, which
    the standard transformations carry, and the axis and unit hints the reader derives. The rungs beneath stay:
    an inverse stage (``Padding``) pops its way back down them, on a cache hit as on a fresh run."""
    from konfai.utils.dataset.attribute import Attribute

    record = Attribute(attributes or {})
    for key in ("Origin", "Spacing", "Direction"):
        if key in record:
            record.pop(key)
    for key in ("OMEAxes", "OMEUnits"):
        while key in record:
            record.pop(key)
    return dict(record)


def declare_geometry(multiscales: Any, attributes: dict[str, Any] | None) -> None:
    """Declare the intrinsic-to-world mapping: the grid's rotation about its origin.

    The dataset-level scale and translation stay the grid's axis-aligned view, exact spacing and origin, which
    is all a scale/translation reader (a viewer, ngff-zarr's ``NgffImage``) takes; the standard transformation
    turns the intrinsic frame about that origin, so an axis-aligned grid declares the identity.
    """
    from ngff_zarr.rfc4 import LPS
    from ngff_zarr.v06.zarr_metadata import (
        Affine,
        CoordinateSystem,
        CoordinateSystemIdentifier,
        Rotation,
        TransformSequence,
        Translation,
    )

    from konfai.utils.dataset.attribute import Attribute
    from konfai.utils.ome_zarr import _unit_factors

    image = multiscales.images[0]
    spatial = [d for d in image.dims if d in "zyx"]
    n = len(spatial)
    record = Attribute(attributes or {})
    flat = record.get_np_array("Direction") if "Direction" in record else np.eye(n).ravel()
    if flat.size != n * n:
        raise DatasetManagerError(f"OME-Zarr direction must contain {n * n} values.")
    direction = flat.reshape(n, n)
    if not np.isfinite(direction).all() or np.linalg.det(direction) == 0:
        raise DatasetManagerError("OME-Zarr direction must be finite and invertible.")
    factors = _unit_factors(image.axes_units, spatial)
    # Units belong to coordinates, so a rotation between differently scaled axes is conjugated.
    linear = direction[::-1, ::-1] * factors[None, :] / factors[:, None]
    matrix = np.eye(len(image.dims))
    indices = [image.dims.index(d) for d in spatial]
    matrix[np.ix_(indices, indices)] = linear
    linear_transform: Rotation | Affine
    if np.allclose(matrix.T @ matrix, np.eye(len(matrix)), atol=1e-10, rtol=0) and np.isclose(np.linalg.det(matrix), 1):
        linear_transform = Rotation(rotation=matrix.tolist())
    else:
        linear_transform = Affine(affine=np.column_stack((matrix, np.zeros(len(matrix)))).tolist())
    intrinsic = multiscales.metadata.intrinsic_coordinate_system
    world = CoordinateSystem(
        name="world",
        axes=[
            dataclasses.replace(a, orientation=LPS.get(a.name) if a.type == "space" else None) for a in intrinsic.axes
        ],
    )
    origin = np.array([image.translation.get(d, 0.0) for d in image.dims])
    transform = TransformSequence(
        input=CoordinateSystemIdentifier(name=intrinsic.name),
        output=CoordinateSystemIdentifier(name=world.name),
        transformations=[linear_transform, Translation(translation=(origin - matrix @ origin).tolist())],
        name="intrinsic_to_world",
    )
    multiscales.metadata = dataclasses.replace(
        multiscales.metadata,
        coordinateSystems=[intrinsic, world],
        coordinateTransformations=[transform],
    )


def read_geometry(multiscales: Any, image: Any) -> dict[str, Any]:
    """Resolve one linear intrinsic-to-world mapping, in millimeters and ITK xyz order."""
    import ngff_zarr
    from ngff_zarr.rfc4 import anatomical_orientation_to_itk_direction

    from konfai.utils.dataset.attribute import Attribute
    from konfai.utils.ome_zarr import _has_displacement_axis, _unit_factors

    dims = list(image.dims)
    xyz = [d for d in "xyz" if d in dims]
    n = len(xyz)
    metadata = multiscales.metadata
    intrinsic = getattr(metadata, "intrinsic_coordinate_system", None)
    transforms = list(metadata.coordinateTransformations or [])
    matrix, offset = np.eye(n), np.zeros(n)
    units = {k: v for k, v in (image.axes_units or {}).items() if v}
    orientations = {k: v for k, v in (image.axes_orientations or {}).items() if v}
    recorded = Attribute((multiscales.root_attributes or {}).get("konfai", {}).get("attributes", {}))
    # RFC-5 marks a field's component axis discrete, and a multiscales transformation has one end at the intrinsic
    # system, which holds that axis: a field transformation cannot be declared on the field itself.
    if _has_displacement_axis(image) and (
        not any(axis.name == "c" and axis.discrete for axis in getattr(intrinsic, "axes", []))
        or any(t.type in ("displacements", "coordinates") for t in transforms)
    ):
        raise DatasetManagerError(
            "This displacement field is no standard RFC-5 field: its component axis is not marked discrete, or it"
            " declares a displacements transformation on itself. KonfAI 1.9.0 and earlier wrote fields so, before 1.8.3"
            " with their components in ITK's order.",
            "Write the field again with this version: from its source, or from a copy the release that wrote it saves"
            " in another format (a TRANSFORM to .mha or :itktransform).",
        )
    # A store written before the standard transformations declared none and kept its grid in the private
    # record; one written since declares its grid and keeps there only the rungs beneath the grid, so whatever
    # geometry it records is history, not the grid.
    if not transforms and any(key in recorded for key in ("Origin", "Spacing", "Direction")):
        raise DatasetManagerError(
            "This OME-Zarr store keeps geometry in private KonfAI attributes.",
            "Rewrite it with RFC-5 coordinate transformations before reading it.",
        )
    if transforms:
        if (
            len(transforms) != 1
            or intrinsic is None
            or transforms[0].input is None
            or transforms[0].output is None
            or transforms[0].input.name != intrinsic.name
        ):
            raise DatasetManagerError("OME-Zarr requires one unambiguous intrinsic-to-world transformation.")
        transform = transforms[0]
        if transform.type in ("displacements", "coordinates"):
            raise DatasetManagerError("A nonlinear OME-Zarr transformation cannot describe an image grid.")
        systems = [s for s in metadata.coordinateSystems if s.name == transform.output.name]
        if len(systems) != 1 or [a.name for a in systems[0].axes] != dims:
            raise DatasetManagerError("OME-Zarr world axes must match the intrinsic axes in order.")
        try:
            entry = ngff_zarr.ngff_transform_to_itk_transform(transform, dims)[0]
        except (ValueError, TypeError, NotImplementedError) as exc:
            raise DatasetManagerError(f"Unsupported OME-Zarr grid transformation: {exc}") from exc
        if entry.transformType.transformParameterization.value != "Affine":
            raise DatasetManagerError("A nonlinear OME-Zarr transformation cannot describe an image grid.")
        parameters = np.asarray(entry.parameters)
        matrix, offset = parameters[: n * n].reshape(n, n), parameters[n * n :]
        units = {a.name: a.unit for a in systems[0].axes if a.unit}
        orientations = {a.name: a.orientation for a in systems[0].axes if a.orientation}
    factors = _unit_factors(units, xyz)
    basis = np.eye(n)
    columns = {
        d: anatomical_orientation_to_itk_direction(o["value"] if isinstance(o, dict) else o.value)
        for d, o in orientations.items()
        if d in xyz
    }
    # ngff-zarr maps the six LPS terms only: any other (dorsal, rostral, ...) gives no direction, so identity.
    if all(column is not None for column in columns.values()):
        for j, d in enumerate(xyz):
            if d in columns:
                vector = np.asarray(columns[d])
                if np.any(vector[n:] != 0):
                    raise DatasetManagerError("OME-Zarr anatomical orientation leaves the image's spatial dimensions.")
                basis[:, j] = vector[:n]
    scale = np.array([image.scale[d] for d in xyz])
    translation = np.array([image.translation[d] for d in xyz])
    # A grid turned about its first pixel, as declare_geometry states it, reads back the numbers stated: recomputed
    # from the matrix, spacing and origin come back a rounding away, and a copy is no longer equal to its source.
    first = np.array([multiscales.images[0].translation[d] for d in xyz])
    turned = matrix @ first + offset
    if np.allclose(turned, first, rtol=1e-12, atol=1e-9):
        turned = first
    linear = basis @ (factors[:, None] * matrix) * np.sign(scale)
    stretch = np.linalg.norm(linear, axis=0)
    stretch = np.where(np.isclose(stretch, factors, rtol=1e-12, atol=0), factors, stretch)
    spacing = stretch * np.abs(scale)
    origin = basis @ (factors * (turned + matrix @ (translation - first)))
    if (
        not np.isfinite(linear).all()
        or not np.isfinite(origin).all()
        or np.any(spacing <= 0)
        or np.linalg.det(linear) == 0
    ):
        raise DatasetManagerError("OME-Zarr geometry must be finite and invertible, with positive spacing.")
    return {
        "Origin": origin.tolist(),
        "Spacing": spacing.tolist(),
        "Direction": (linear / stretch).ravel().tolist(),
        "units": units,
    }
