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

"""FireANTs' B-spline free-form deformation: ITK's BSplineTransform, optimized on FireANTs' pyramid."""

import numpy as np
import pytest
import SimpleITK as sitk
import torch
from impact_reg_konfai.models.fireants_bspline import BSplineGrid, _Nodes


def _reference(size, spacing) -> sitk.Image:
    """An image of ``size`` (x, y, z) with that spacing, off the origin and turned about an axis."""
    image = sitk.Image(list(size), sitk.sitkFloat32)
    image.SetSpacing(spacing)
    image.SetOrigin([3.0, -2.0, 5.0][: len(size)])
    angle = 0.3
    turn = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    direction = np.eye(len(size))
    direction[:2, :2] = turn
    image.SetDirection(direction.ravel().tolist())
    return image


@pytest.mark.parametrize(("size", "spacing"), [((23, 17, 12), (1.2, 0.8, 2.0)), ((19, 26), (0.7, 1.1))])
def test_the_grid_is_itk_s_bspline_transform(size, spacing):
    """The grid is the one ITK's BSplineTransformInitializer lays, and coefficients on it give the displacement ITK's
    BSplineTransform holding them gives, on the image's grid and on a coarser level of it."""
    reference = _reference(size, spacing)
    grid = BSplineGrid(reference, 7.0)
    coefficients = torch.randn(
        (len(size), *grid.nodes[::-1]), generator=torch.Generator().manual_seed(0), dtype=torch.float64
    )
    transform = grid.transform(coefficients)
    laid = sitk.BSplineTransformInitializer(reference, grid.mesh)
    assert np.allclose(transform.GetTransformDomainOrigin(), laid.GetTransformDomainOrigin(), atol=1e-12)
    assert np.allclose(
        transform.GetTransformDomainPhysicalDimensions(), laid.GetTransformDomainPhysicalDimensions(), atol=1e-12
    )
    expected = sitk.TransformToDisplacementField(
        transform,
        sitk.sitkVectorFloat64,
        reference.GetSize(),
        reference.GetOrigin(),
        reference.GetSpacing(),
        reference.GetDirection(),
    )
    ours = grid.field(coefficients, tuple(size[::-1])).numpy()
    assert np.allclose(ours, sitk.GetArrayFromImage(expected), atol=1e-9)
    # A level of half as many points spans the image as FireANTs' levels do (align_corners).
    level = [max(2, n // 2) for n in size]
    coarse_spacing = [s * (n - 1) / (m - 1) for s, n, m in zip(spacing, size, level, strict=True)]
    expected = sitk.TransformToDisplacementField(
        transform, sitk.sitkVectorFloat64, level, reference.GetOrigin(), coarse_spacing, reference.GetDirection()
    )
    ours = grid.field(coefficients, tuple(level[::-1])).numpy()
    assert np.allclose(ours, sitk.GetArrayFromImage(expected), atol=1e-9)


def test_a_finer_grid_fits_the_field_of_a_coarser_one():
    """A grid refits its own coefficients as they are, and a finer one the field of a coarser one: the refinement
    between the scales of elastix's grid spacing schedule. Its transpose takes a box's gradient to the nodes."""
    reference = _reference((23, 17, 12), (1.2, 0.8, 2.0))
    coarse, fine = BSplineGrid(reference, 16.0), BSplineGrid(reference, 6.0)
    generator = torch.Generator().manual_seed(1)
    coefficients = torch.randn((3, *coarse.nodes[::-1]), generator=generator, dtype=torch.float64)
    shape = (12, 17, 23)
    assert torch.allclose(coarse.refit(coarse, coefficients, shape), coefficients, atol=1e-8)
    field = coarse.field(coefficients, shape)
    refined = fine.field(fine.refit(coarse, coefficients, shape), shape)
    assert float((refined - field).abs().max()) < 0.05 * float(field.abs().max())
    low, high = [3, 5, 2], [9, 14, 20]
    box = [b - a for a, b in zip(low, high, strict=True)]
    gradient = torch.randn((*box, 3), generator=generator, dtype=torch.float64)
    leaf = coefficients.clone().requires_grad_()
    coarse.field(leaf, shape, low, high).backward(gradient)
    assert torch.allclose(coarse.adjoint(gradient, shape, low, high), leaf.grad, atol=1e-10)


def test_the_bending_energy_of_a_quadratic_is_its_second_derivative_squared():
    """A cubic B-spline reproduces the quadratics: coefficients i_x^2 on one component give d2u/dx2 = 2 / cell_x^2
    everywhere, and i_x i_y on another d2u/dxdy = 1 / (cell_x cell_y), counted for both orders of the axes."""
    reference = _reference((23, 17, 12), (1.2, 0.8, 2.0))
    grid = BSplineGrid(reference, 5.0)
    nodes = [torch.arange(n, dtype=torch.float64) for n in grid.nodes[::-1]]  # z, y, x
    _, y, x = torch.meshgrid(*nodes, indexing="ij")
    cell_x, cell_y = grid.cell[0], grid.cell[1]
    shape = (12, 17, 23)
    squared = torch.zeros((3, *x.shape), dtype=torch.float64)
    squared[1] = x**2
    assert float(grid.bending(squared, shape)) == pytest.approx(4 / cell_x**4)
    crossed = torch.zeros_like(squared)
    crossed[2] = x * y
    assert float(grid.bending(crossed, shape)) == pytest.approx(2 / (cell_x * cell_y) ** 2)


def test_the_last_scale_s_cells_are_the_spacing_asked():
    """A stage that stops at scale 2 ends on cells of the spacing asked, and starts at scale 4 on twice as wide."""

    class Stage(_Nodes):
        scales, dims, device, dtype = (4, 2), 3, "cpu", torch.float32

    stage = Stage()
    stage._start(_reference((40, 40, 40), (1.0, 1.0, 1.0)), 5.0, 0.1, 0.0)
    assert stage.grid.mesh == [5, 5, 5]
    stage._refine(2, (20, 20, 20))
    assert stage.grid.mesh == [9, 9, 9] and max(stage.grid.cell) <= 5.0


def _blob(shift_mm: float) -> sitk.Image:
    """A smooth blob on a 32^3 grid of 1.5 mm, moved by ``shift_mm`` along x."""
    z, y, x = np.mgrid[:32, :32, :32].astype(np.float64) * 1.5
    values = np.exp(-((x - 24.0 - shift_mm) ** 2 + (y - 22.0) ** 2 + (z - 23.0) ** 2) / 60.0)
    values += 0.5 * np.exp(-((x - 18.0 - shift_mm) ** 2 + (y - 28.0) ** 2 + (z - 20.0) ** 2) / 30.0)
    image = sitk.GetImageFromArray(values.astype(np.float32))
    image.SetSpacing((1.5, 1.5, 1.5))
    return image


def test_a_bspline_stage_finds_a_shift_and_writes_itk_s_transform():
    """The B-spline stage alone brings a blob moved by 3 mm back, and its native form, the affine composed with the
    BSplineTransform, gives the field it writes otherwise."""
    pytest.importorskip("fireants")
    from impact_reg_konfai.models import fireants

    fixed, moving = _blob(0.0), _blob(3.0)
    settings = ([2, 1], [1, 1], [60, 40], 3, "mse", 0.01, "none", "none", "bspline", "mse", 0.25, 0.5, 1.0, 0, [])
    field = fireants.FireANTsEngine(*settings, transform_type="field", bspline_spacing=12.0).register(fixed, moving, -1)
    center = field[(slice(None), 15, 15, 16)]
    assert abs(float(center[0]) - 3.0) < 0.6 and float(np.abs(center[1:]).max()) < 0.6
    native = fireants.FireANTsEngine(*settings, transform_type="native", bspline_spacing=12.0).register(
        fixed, moving, -1
    )
    assert isinstance(native, sitk.CompositeTransform)
    assert any(
        isinstance(leaf, sitk.BSplineTransform)
        for leaf in (native.GetNthTransform(i).Downcast() for i in range(native.GetNumberOfTransforms()))
    )
    written = sitk.TransformToDisplacementField(
        native, sitk.sitkVectorFloat64, fixed.GetSize(), fixed.GetOrigin(), fixed.GetSpacing(), fixed.GetDirection()
    )
    assert np.allclose(np.moveaxis(sitk.GetArrayFromImage(written), -1, 0), field, atol=1e-3)
