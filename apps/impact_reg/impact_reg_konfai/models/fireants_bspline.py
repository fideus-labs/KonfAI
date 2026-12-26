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

"""A cubic B-spline free-form deformation on FireANTs' pyramid and losses: elastix's transform.

The displacement u of the fixed image's physical points lies on ITK's ``BSplineTransform`` control grid (order 3) over
the fixed image: its domain over the image's pixels along the image's own axes, cut into cells of ``spacing`` at most
(the reference's units: the engine registers in pixels of the fixed image's finest axis), with a node more on either
side. The moving image is read at A(x + u(x)), A the linear stages' affine: the transform is the composite of A and
that ``BSplineTransform``, whose coefficients are the ones optimized, on the whole pair (``BSplineRegistration``) or
over boxes of it (``SampledBSplineRegistration``)."""

from __future__ import annotations

import math

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F

from ..ooc import fireants_gaussians, fireants_level_sizes, tiles, to_array
from .fireants import FireANTsEngine
from .fireants_sampled import _box_coordinates, sampled_deformable_class


def _cubic(t: torch.Tensor, order: int) -> torch.Tensor:
    """The centered cubic B-spline at ``t``, or its first or second derivative (``order``)."""
    a = t.abs()
    if order == 0:
        inner, outer = (4 - 6 * a**2 + 3 * a**3) / 6, (2 - a) ** 3 / 6
    else:
        inner, outer = (
            (t * (1.5 * a - 2), -t.sign() * (2 - a) ** 2 / 2),
            (3 * a - 2, 2 - a),
        )[order - 1]
    return torch.where(a < 1, inner, torch.where(a < 2, outer, torch.zeros_like(a)))


def _contract(tensor: torch.Tensor, matrices) -> torch.Tensor:
    """``tensor`` ``[D, *axes]`` with each axis contracted with its matrix ``[out, in]``, in order."""
    for matrix in matrices:  # each contraction moves its axis last: they come out in order
        tensor = torch.tensordot(tensor, matrix, dims=([1], [1]))
    return tensor


#: How far ITK's ``BSplineTransformInitializer`` lays the domain past the outer faces of the image's pixels, in pixels
#: (its ``BSplineTransformDomainEpsilon``).
_MARGIN = 2.0**-3


class BSplineGrid:
    """ITK's ``BSplineTransform`` control grid over ``reference`` (an image or its header), on the lattice
    ``BSplineTransformInitializer`` lays, indexed along the image's own axes (which it may flip), its cells ``spacing``
    at most (the reference's units): along each axis (x, y, z) the image's extent to the outer faces of its first and
    last pixels and ``_MARGIN`` past them, in ``mesh`` cells, and ``mesh + 3`` nodes, the first one cell before the
    domain. KonfAI evaluates a stored ``BSplineTransform`` point by point (``konfai.data.sampling``); on the regular
    points of a level its weights are a product of one matrix an axis, whose transpose gives the gradient. A level of
    ``shape`` (numpy order) lays its points over the image as FireANTs' levels do, its first and last on the image's
    (``align_corners``); ``low`` and ``high`` bound a box of it, the whole level by default."""

    def __init__(self, reference, spacing: float) -> None:
        self.reference = reference
        self.size, self.pixel = list(reference.GetSize()), list(reference.GetSpacing())
        extents = [(n + 2 * _MARGIN) * s for n, s in zip(self.size, self.pixel, strict=True)]
        self.mesh = [max(1, math.ceil(extent / spacing)) for extent in extents]
        self.cell = [extent / mesh for extent, mesh in zip(extents, self.mesh, strict=True)]
        self.nodes = [mesh + 3 for mesh in self.mesh]
        self._grams: dict = {}

    def _rows(self, x: int, count: int, start: int, stop: int, device, dtype, order: int = 0) -> torch.Tensor:
        """The nodes' weights ``[stop - start, nodes]`` along axis ``x`` (x, y, z) at points ``[start, stop)`` of the
        ``count`` a level lays along it, or their ``order``-th derivative (the reference's units)."""
        index = torch.linspace(0, self.size[x] - 1, count, device=device, dtype=dtype)[start:stop]
        position = (index + 0.5 + _MARGIN) * (self.pixel[x] / self.cell[x]) + 1  # in nodes, from the first one
        offsets = position[:, None] - torch.arange(self.nodes[x], device=device, dtype=dtype)
        return _cubic(offsets, order) / self.cell[x] ** order

    def basis(self, shape, low=None, high=None, device=None, dtype=torch.float32, order=0) -> list[torch.Tensor]:
        """Each numpy axis' nodes' weights ``[points, nodes]`` at the points of the box along it, or their
        ``order``-th derivative along the axis."""
        low, high, dims = low or [0] * len(shape), high or list(shape), len(shape)
        return [
            self._rows(dims - 1 - axis, count, start, stop, device, dtype, order)
            for axis, (count, start, stop) in enumerate(zip(shape, low, high, strict=True))
        ]

    def grams(self, shape, device, dtype) -> list[list[torch.Tensor]]:
        """Per derivative order (0 to 2), each numpy axis' Gram matrix ``[nodes, nodes]`` of its weights over the
        points of a level of ``shape``; kept for the level."""
        key = (tuple(shape), str(device), dtype)
        if key not in self._grams:
            self._grams[key] = [
                [rows.T @ rows for rows in self.basis(shape, device=device, dtype=dtype, order=order)]
                for order in range(3)
            ]
        return self._grams[key]

    def field(self, coefficients: torch.Tensor, shape, low=None, high=None) -> torch.Tensor:
        """The displacement ``[*box, D]`` (the reference's units, x y z) the nodes' ``coefficients`` ``[D, *nodes]``
        (numpy order) give over the box."""
        rows = self.basis(shape, low, high, coefficients.device, coefficients.dtype)
        return _contract(coefficients, rows).movedim(0, -1)

    def adjoint(self, gradient: torch.Tensor, shape, low=None, high=None) -> torch.Tensor:
        """``field``'s transpose: the gradient ``[D, *nodes]`` of a loss with respect to the coefficients, from its
        gradient ``[*box, D]`` with respect to the displacement over the box."""
        rows = self.basis(shape, low, high, gradient.device, gradient.dtype)
        return _contract(gradient.movedim(-1, 0), [row.T for row in rows])

    def refit(self, coarser: BSplineGrid, coefficients: torch.Tensor, shape) -> torch.Tensor:
        """The coefficients ``[D, *nodes]`` whose displacement on a level of ``shape`` is nearest, in least squares,
        the one ``coarser``'s ``coefficients`` give there: the tensor product's pseudo-inverse is its axes', so the
        field is never formed."""
        device = coefficients.device
        new, old = (grid.basis(shape, device=device, dtype=torch.float64) for grid in (self, coarser))
        matrices = [torch.linalg.pinv(n) @ o for n, o in zip(new, old, strict=True)]
        return _contract(coefficients.double(), matrices).to(coefficients.dtype)

    def bending(self, coefficients: torch.Tensor, shape) -> torch.Tensor:
        """elastix's ``TransformBendingEnergyPenalty`` of the displacement: the mean over the points of a level of
        ``shape`` of its second derivatives squared, every component and pair of axes, from the coefficients alone (a
        sum of squares over a grid of points is their quadratic form in each axis' Gram matrix). The axes are the
        image's: the sum is the same along any orthonormal ones."""
        grams = self.grams(shape, coefficients.device, coefficients.dtype)
        dims, energy = len(shape), coefficients.new_zeros(())
        for j in range(dims):
            for k in range(j, dims):
                matrices = [grams[(axis == j) + (axis == k)][axis] for axis in range(dims)]
                energy = energy + (1 if j == k else 2) * (coefficients * _contract(coefficients, matrices)).sum()
        return energy / math.prod(shape)

    def transform(self, coefficients: torch.Tensor) -> sitk.BSplineTransform:
        """The ``BSplineTransform`` whose nodes hold ``coefficients``."""
        dims = len(self.size)
        direction = np.asarray(self.reference.GetDirection(), dtype=np.float64).reshape(dims, dims)
        transform = sitk.BSplineTransform(dims, 3)
        # Half a pixel and the margin before the first one's center, along the image's axes.
        corner = np.asarray(self.reference.GetOrigin()) - direction @ ((0.5 + _MARGIN) * np.asarray(self.pixel))
        transform.SetTransformDomainOrigin(corner.tolist())
        transform.SetTransformDomainDirection(direction.ravel().tolist())
        transform.SetTransformDomainPhysicalDimensions([c * m for c, m in zip(self.cell, self.mesh, strict=True)])
        transform.SetTransformDomainMeshSize(self.mesh)
        transform.SetParameters(coefficients.detach().double().cpu().numpy().ravel().tolist())
        return transform


class _Nodes:
    """The coefficients of a B-spline stage on FireANTs' scales and their Adam, ``optimizer_lr`` pixels of the
    reference a step. As elastix's grid spacing schedule, the last scale's grid has cells ``spacing`` wide and the
    others' as many times wider as their scale is coarser: a regularization, then refined, each grid's coefficients
    fitted to the field the one before left.
    ``bending`` weighs elastix's bending energy penalty, added to the loss (``BSplineGrid.bending``)."""

    def _start(self, reference, spacing: float, optimizer_lr: float, bending: float) -> None:
        self._spacing, self._lr = float(spacing) / self.scales[-1], float(optimizer_lr) * min(reference.GetSpacing())
        self._bending = float(bending)
        self.grid = BSplineGrid(reference, self._spacing * self.scales[0])
        self._set(torch.zeros((self.dims, *self.grid.nodes[::-1]), device=self.device, dtype=self.dtype))

    def _penalty(self, shape) -> torch.Tensor | float:
        """The weighted bending energy on a level of ``shape``; 0 when it is off."""
        return self._bending * self.grid.bending(self.coefficients, shape) if self._bending else 0.0

    def _set(self, coefficients: torch.Tensor) -> None:
        self.coefficients = coefficients.requires_grad_()
        self._optimizer = torch.optim.Adam([self.coefficients], lr=self._lr)

    def _refine(self, scale: float, shape) -> None:
        """The grid of ``scale``, its coefficients fitted on this level's points (``shape``)."""
        grid = BSplineGrid(self.grid.reference, self._spacing * scale)
        if grid.nodes != self.grid.nodes:
            coefficients = grid.refit(self.grid, self.coefficients.detach(), shape)
            self.grid = grid
            self._set(coefficients)

    def _points(self, low, high, shape) -> torch.Tensor:
        """The physical points ``[*box, D]`` of a box of a level of the fixed image of ``shape``."""
        dims = self.dims
        to_physical = self.fixed_images.get_torch2phy().to(self.dtype)[0]
        identity = _box_coordinates(low, high, shape, self.device, self.dtype)[0]
        return identity @ to_physical[:dims, :dims].T + to_physical[:dims, dims]

    def transform(self) -> sitk.Transform:
        """The composite of A and the ``BSplineTransform``: x to A(x + u(x))."""
        linear = FireANTsEngine._affine_to_sitk(self._affine[None])
        return sitk.CompositeTransform([linear, self.grid.transform(self.coefficients)])


def bspline_registration_class():
    """``BSplineRegistration``, on FireANTs' ``AbstractRegistration``; imported lazily, FireANTs being optional."""
    from fireants.registration.abstract import AbstractRegistration

    class BSplineRegistration(_Nodes, AbstractRegistration):
        """FireANTs' scales, levels and losses on the coefficients of a ``BSplineGrid`` of the reference (``_Nodes``);
        ``init_affine`` (physical, fixed to moving) is A."""

        def __init__(
            self,
            scales,
            iterations,
            fixed_images,
            moving_images,
            *,
            reference: sitk.Image,
            spacing: float,
            loss_type: str = "cc",
            loss_params: dict | None = None,
            custom_loss=None,
            cc_kernel_size: int = 3,
            optimizer_lr: float = 0.25,
            init_affine: torch.Tensor | None = None,
            bending: float = 0.0,
        ) -> None:
            super().__init__(
                scales=scales,
                iterations=iterations,
                fixed_images=fixed_images,
                moving_images=moving_images,
                loss_type=loss_type,
                custom_loss=custom_loss,
                cc_kernel_size=cc_kernel_size,
                loss_params=loss_params or {},
                progress_bar=False,
            )
            eye = torch.eye(self.dims + 1, device=self.device, dtype=self.dtype)
            self._affine = eye if init_affine is None else init_affine.reshape(eye.shape).to(eye)
            self._start(reference, spacing, optimizer_lr, bending)

        def _levels(self, scale: float):
            """The fixed and moving images at ``scale``, as the sampled stage computes them: smoothed then read on the
            level's grid (``align_corners``); at the last scale, the moving one as it is, the fixed one interpolated
            onto FireANTs' grid where an axis is under its smallest size."""
            fixed, moving = self.fixed_images(), self.moving_images()
            size, mode = fireants_level_sizes(fixed.shape[2:], scale), self.fixed_images.interpolate_mode
            if scale > 1:
                gaussians = fireants_gaussians(fixed.shape[2:], size, fixed.device)
                moving_size = fireants_level_sizes(moving.shape[2:], scale)
                fixed, moving = (self._smooth_image_not_mask(image, gaussians) for image in (fixed, moving))
                moving = F.interpolate(moving, size=moving_size, mode=mode, align_corners=True)
            if size != list(fixed.shape[2:]):
                fixed = F.interpolate(fixed, size=size, mode=mode, align_corners=True)
            return fixed, moving

        def optimize(self) -> None:
            dims = self.dims
            to_moving = self.moving_images.get_phy2torch().to(self.dtype)[0] @ self._affine
            for scale, iterations in zip(self.scales, self.iterations, strict=True):
                self.convergence_monitor.reset()
                if hasattr(self.loss_fn, "set_current_scale_and_iterations"):
                    self.loss_fn.set_current_scale_and_iterations(scale, iterations)
                fixed, moving = self._levels(scale)
                shape = tuple(fixed.shape[2:])
                points = self._points([0] * dims, shape, shape)
                self._refine(scale, shape)
                for _ in range(iterations):
                    self._optimizer.zero_grad()
                    at = (points + self.grid.field(self.coefficients, shape)) @ to_moving[:dims, :dims].T
                    moved = F.grid_sample(moving, (at + to_moving[:dims, dims])[None], align_corners=True)
                    loss = self.loss_fn(moved, fixed) + self._penalty(shape)
                    loss.backward()
                    self._optimizer.step()
                    if self.convergence_monitor.converged(loss.item()):
                        break

        def get_warp_parameters(self, *args, **kwargs):
            raise NotImplementedError("A B-spline stage gives its transform (transform).")

        get_inverse_warp_parameters = get_warp_parameters

    return BSplineRegistration


def sampled_bspline_registration_class():
    """``SampledBSplineRegistration``, on the sampled greedy stage; imported lazily, FireANTs being optional."""

    class SampledBSplineRegistration(_Nodes, sampled_deformable_class()):
        """``BSplineRegistration`` over the boxes of the sampled greedy stage, its levels, draws and losses: each box
        reads its displacement from the nodes over it, and the loss's gradient with respect to it, exact on the box's
        own pixels, goes back to them through the same weights (``BSplineGrid.adjoint``). Once every box has added
        its own, the iteration's Adam step on the coefficients is the whole level's. The coefficients stay on the
        device: (n / spacing)^D nodes. ``reference`` is the fixed image's header.

        ponytail: a drawn iteration (``samples``) reads its boxes whole, as the greedy stage does; the 4^D weights of
        each point would read the points alone."""

        def __init__(
            self, *args, reference, spacing: float, optimizer_lr: float = 0.25, bending: float = 0.0, **kwargs
        ) -> None:
            super().__init__(
                *args,
                symmetric=False,
                smooth_warp_sigma=0.0,
                smooth_grad_sigma=0.0,
                optimizer_lr=optimizer_lr,
                # The coefficients, their gradient and Adam's two moments, at the last scale.
                beside=4 * 4 * reference.GetDimension() * math.prod(BSplineGrid(reference, spacing).nodes),
                **kwargs,
            )
            self._start(reference, spacing, optimizer_lr, bending)
            # u (physical) in the moving grid's normalized coordinates, where the affine sends it.
            self._linear = (self.moving_images.get_phy2torch().to(self.dtype)[0] @ self._affine)[:-1, :-1]

        def _set_grid(self, grid, scale: float = 1) -> None:
            self._shape = list(grid)
            self._refine(scale, grid)

        def _read_warps(self, low, high) -> dict[str, torch.Tensor]:
            with torch.no_grad():
                field = self.grid.field(self.coefficients, self._shape, low, high)
            return {"fwd": (field @ self._linear.T)[None]}

        def _moments(self, tile, gradients, steps: int) -> dict[str, float]:
            (gradient,) = gradients
            added = self.grid.adjoint(gradient[0] @ self._linear, self._shape, *tile)
            known = self.coefficients.grad
            self.coefficients.grad = added if known is None else known + added
            return {}

        def _steps(self, boxes, grid, largest, steps) -> float:
            penalty = 0.0
            if self._bending:  # the level's whole, from the coefficients
                term = self._penalty(self._shape)
                term.backward()
                penalty = float(term.detach())
            self._optimizer.step()
            self._optimizer.zero_grad()
            return penalty

        @torch.no_grad()
        def write_field(self, field: np.ndarray, block: int = 96) -> None:
            """A(x + u(x)) - x, physical, on the fixed grid, written block by block to ``field`` (``[*grid, D]``)."""
            fixed, _ = self._sources
            grid, dims = list(fixed.shape), self.dims
            for start, stop in tiles(grid, block):
                points = self._points(start, stop, grid)
                moved = points + self.grid.field(self.coefficients, grid, start, stop)
                total = moved @ self._affine[:dims, :dims].T + self._affine[:dims, dims] - points
                to_array(field[tuple(slice(a, b) for a, b in zip(start, stop, strict=True))], total)

    return SampledBSplineRegistration
