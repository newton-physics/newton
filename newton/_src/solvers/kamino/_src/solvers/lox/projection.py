# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Jacobi and colored Gauss--Seidel schedules of the LOX projection sweeps.

Both schedules share the same row updates (see :mod:`.projection_kernels`).
Jacobi projects every row in each sweep; colored Gauss--Seidel projects one
color at a time, applying the body corrections between colors, and finishes
with one Jacobi smoothing sweep. The ordered color sweeps favor the rows of the
last colors; the order-independent smoothing sweep restores the symmetry of the
result, e.g. between identical contacts of a symmetric body.

Each sweep is one row-parallel launch. When the worlds fill the device or their
rows are few, one thread block runs every sweep of a world, in a single launch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import warp as wp

from ...core.types import mat66f, vec6f
from .anderson import AndersonProjection
from .coloring import RowColoring
from .nesterov import NesterovAcceleration
from .projection_kernels import (
    _apply_twist_delta,
    _find_side_offsets,
    _gather_sweep,
    _key_row_sides,
    _prepare_box_blocks,
    _prepare_contact_blocks,
    _prepare_physical_spatial_contacts,
    _prepare_spatial_contacts,
    _regularize_contact_solve_blocks,
    _scale_contact_reactions,
    _warmstart_box_rows,
    _warmstart_contacts,
    _warmstart_spatial_contacts,
    make_sweep_kernel,
)
from .system_kernels import ProjectionWeights
from .types import ProjectionAcceleration, ProjectionData
from .world_projection_kernels import NoAccelerationState, can_project_by_world, make_project_by_world_kernel

if TYPE_CHECKING:
    from .types import LOXProblemData

###
# Module interface
###

__all__ = [
    "ProjectionSchedule",
]

###
# Module configs
###

wp.set_module_options({"enable_backward": False})


###
# Constants
###


_SWEEP_BLOCK_DIM = 128


_JACOBI_BLOCKS_PER_SM = 5


_COLORED_BLOCKS_PER_SM = 2


_JACOBI_WORLD_BLOCK_DIM = 128


_COLORED_WORLD_BLOCK_DIM = 64


###
# Interfaces
###


class _SweepGather:
    """Collect row corrections for deterministic projection sweeps.

    Each row writes separate twist corrections for bodies A and B. Once per step,
    ``prepare`` groups those slots by body so each sweep can sum them in a fixed
    order: box rows before contacts, in row order, with side A before side B.
    """

    def __init__(self, p: LOXProblemData):
        nbox = p.box_rows.capacity
        rows = nbox + p.contact_rows.capacity
        self.side_count = 2 * rows
        # radix_sort_pairs uses the second half of each integer array as scratch.
        self.keys = wp.empty(2 * self.side_count, dtype=wp.int32, device=p.device)
        self.sides = wp.empty_like(self.keys)
        self.offsets = wp.empty(p.num_bodies + 1, dtype=wp.int32, device=p.device)
        self.deltas = wp.empty(self.side_count, dtype=vec6f, device=p.device)
        by_row = self.deltas.reshape((rows, 2))
        self.box = by_row[:nbox] if nbox else None
        self.contact = by_row[nbox:] if p.contact_rows.capacity else None

    def prepare(self, p: LOXProblemData):
        for rows, offset in ((p.box_rows, 0), (p.contact_rows, p.box_rows.capacity)):
            wp.launch(
                _key_row_sides,
                dim=rows.capacity,
                inputs=[rows.body_a, rows.body_b, offset, p.num_bodies],
                outputs=[self.keys, self.sides],
                device=p.device,
            )
        wp.utils.radix_sort_pairs(self.keys, self.sides, self.side_count, end_bit=p.num_bodies.bit_length())
        wp.launch(
            _find_side_offsets,
            dim=self.offsets.size,
            inputs=[self.keys, self.side_count],
            outputs=[self.offsets],
            device=p.device,
        )
        self.deltas.zero_()


class ProjectionSchedule:
    """Prepare and run the projection sweeps of one LOX problem.

    Args:
        problem_data: Box rows, contacts, and body incidence of the LOX problem.
        color_count: Maximum number of Gauss--Seidel colors; one selects Jacobi.
        acceleration: Acceleration of the projection sweeps.
        contact_proximal_regularization: Relative proximal regularization of the diagonal of the local
            contact solve blocks.
        contact_proximal_warmstart_scale: Scale of the warm-start reactions that the first splitting
            iterations pull the local contact solves toward.
        contact_proximal_target_iterations: Number of first splitting iterations that pull toward the
            scaled warm start; zero disables the target.
        iteration_count: Splitting iterations performed so far by each world; required with a target.
    """

    def __init__(
        self,
        problem_data: LOXProblemData,
        color_count: int,
        acceleration: ProjectionAcceleration = ProjectionAcceleration.NONE,
        *,
        contact_proximal_regularization: float = 0.0,
        contact_proximal_warmstart_scale: float = 1.0,
        contact_proximal_target_iterations: int = 0,
        iteration_count: wp.array[wp.int32] | None = None,
        deterministic: bool = False,
    ):
        self.problem_data = problem_data
        self.device = problem_data.device
        self._deterministic = bool(deterministic)
        self._data = ProjectionData(problem_data, color_count, acceleration)
        self._acceleration = acceleration
        self.contact_proximal_regularization = float(contact_proximal_regularization)
        """Relative proximal regularization of the diagonal of the local contact solve blocks."""
        self.contact_proximal_warmstart_scale = float(contact_proximal_warmstart_scale)
        """Scale of the warm-start reactions that form the proximal target."""
        self.contact_proximal_target_iterations = int(contact_proximal_target_iterations)
        """Number of first splitting iterations that pull toward the proximal target."""
        self.iteration_count = iteration_count
        """Splitting iterations performed so far by each world."""
        self.contact_proximal_target: wp.array[wp.vec3f] | None = None
        """Scaled warm-start reaction of each contact, the proximal target of the first iterations, or ``None``."""
        # The target only acts through the proximal weight, so a zero regularization leaves nothing to pull
        contact_capacity = problem_data.contact_rows.capacity
        if (
            self.contact_proximal_target_iterations > 0
            and self.contact_proximal_regularization > 0.0
            and contact_capacity > 0
        ):
            if iteration_count is None:
                raise ValueError("a proximal target requires the per-world iteration count")
            self.contact_proximal_target = wp.zeros(contact_capacity, dtype=wp.vec3f, device=self.device)
        data = self._data
        self.coloring = RowColoring(problem_data, data.coloring) if data.coloring is not None else None
        self.color_count = data.coloring.color_count if data.coloring is not None else 1
        colored = self.coloring is not None
        self.nesterov = NesterovAcceleration(problem_data, data.nesterov) if data.nesterov is not None else None
        self.anderson = AndersonProjection(problem_data, data.anderson) if data.anderson is not None else None

        row_capacity = problem_data.box_rows.capacity + problem_data.contact_rows.capacity
        blocks_per_sm = _COLORED_BLOCKS_PER_SM if colored else _JACOBI_BLOCKS_PER_SM
        self._gather = (
            _SweepGather(problem_data) if self._deterministic and self.device.is_cuda and row_capacity else None
        )
        self._worker_count = row_capacity
        if self.device.is_cuda:
            max_workers = max(_SWEEP_BLOCK_DIM, self.device.sm_count * blocks_per_sm * _SWEEP_BLOCK_DIM)
            self._worker_count = min(row_capacity, max_workers)
        if colored:
            self._world_block_dim = _COLORED_WORLD_BLOCK_DIM
            self._by_world = not self._deterministic and can_project_by_world(
                self.device,
                problem_data.num_worlds,
                problem_data.max_world_body_count,
                (row_capacity + self.color_count - 1) // self.color_count,
                _COLORED_WORLD_BLOCK_DIM,
                min_blocks_per_sm=1,
            )
        else:
            self._world_block_dim = _JACOBI_WORLD_BLOCK_DIM
            self._by_world = not self._deterministic and can_project_by_world(
                self.device,
                problem_data.num_worlds,
                problem_data.max_world_body_count,
                row_capacity,
                _JACOBI_WORLD_BLOCK_DIM,
            )
        if data.coloring is not None and not self._by_world:
            # Only the per-world sweeps read the rows of each color of each world
            data.coloring.world_color_count = None
            data.coloring.world_color_cursor = None
            data.coloring.world_color_box_count = None
            data.coloring.world_order = None

    ###
    # Properties
    ###

    @property
    def data(self) -> ProjectionData:
        """Returns the local blocks, the sweep buffer, and the coloring or acceleration state."""
        return self._data

    ###
    # Public API
    ###

    def set_proximal_target(self) -> None:
        """Set the proximal target from the warm-start reactions of the time step."""
        if self.contact_proximal_target is None:
            return
        rows = self.problem_data.contact_rows
        wp.launch(
            _scale_contact_reactions,
            dim=rows.capacity,
            inputs=[rows.reaction, self.contact_proximal_warmstart_scale],
            outputs=[self.contact_proximal_target],
            device=self.device,
        )

    def prepare(self, inverse_weight: wp.array[mat66f], world_failed: wp.array[wp.bool]) -> None:
        """Color the rows and prepare the local blocks for the current body weights.

        Args:
            inverse_weight: Inverse body weight ``W^-1`` of each body.
            world_failed: Failure flag of each world, set for worlds with an invalid local block.
        """
        p = self.problem_data
        self._weights = self._prepare_weights(inverse_weight)
        if self._gather is not None:
            self._gather.prepare(p)
        if self.coloring is not None:
            self.coloring.build()
            # The colored sweeps split each body over the rows of a color, the smoothing sweep over all its rows
            self._prepare_blocks(
                inverse_weight,
                self._data.coloring.occupancy,
                self._data.coloring.box.color,
                self._data.coloring.contact.color,
                p.body_incidence,
                world_failed,
            )
        else:
            self._prepare_blocks(inverse_weight, p.body_incidence, None, None, None, world_failed)
        if self.anderson is not None:
            self.anderson.reset()
        if self.nesterov is not None:
            self.nesterov.reset()

    def project(
        self,
        iterations: int,
        recycle: bool,
        world_active: wp.array[wp.bool],
        world_failed: wp.array[wp.bool],
        body_world: wp.array[wp.int32],
        projected_twist: wp.array[vec6f],
    ) -> None:
        """Warm start with the current reactions and run the projection sweeps with the weights of :meth:`prepare`.

        Worlds that already failed are skipped, and any failed local update marks
        its world in ``world_failed``.

        Args:
            iterations: Number of sweeps; a colored sweep visits every color once.
            recycle: Whether the acceleration carries its state from the previous splitting iteration.
            world_active: Worlds to project.
            world_failed: Failure flag of each world.
            body_world: World of each body.
            projected_twist: Projected body twists, updated in place.
        """
        self._begin_outer_iteration(world_active, recycle=recycle)
        if self._by_world:
            self._project_by_world(iterations, recycle, world_active, self._weights, projected_twist, world_failed)
            return

        if self.nesterov is not None:
            self.nesterov.begin(world_active, iterations - 1 + int(recycle), recycle=recycle)
        self._warmstart(world_active, self._weights, world_failed)
        self._apply(body_world, world_active, world_failed, projected_twist)
        if self.nesterov is not None:
            self.nesterov.begin_twists(body_world, world_active, world_failed, recycle, projected_twist)
            if recycle:
                # The extrapolation deferred from the last sweep of the previous splitting iteration;
                # a world without row history restarts its momentum here and stays at its warm start
                self.nesterov.extrapolate(body_world, world_active, world_failed, projected_twist)

        if self.anderson is not None:
            self.anderson.begin_map(world_active, world_failed)
        for iteration in range(iterations):
            for color in range(self.color_count):
                self._sweep(color, world_active, self._weights, projected_twist, world_failed, body_world)
            if self.anderson is not None:
                self.anderson.finish_map(world_active, world_failed, self._weights, self._data.twist_delta)
                self._apply(body_world, world_active, world_failed, projected_twist)
            if self.nesterov is not None and iteration + 1 < iterations:
                self.nesterov.extrapolate(body_world, world_active, world_failed, projected_twist)
        if self.coloring is not None:
            # An order-independent Jacobi sweep restores the symmetry lost to the color ordering.
            self._sweep(0, world_active, self._weights, projected_twist, world_failed, body_world, smoothing=True)
        if self.nesterov is not None and recycle:
            self.nesterov.end_twists(body_world, world_active, world_failed, projected_twist)

    ###
    # Internals
    ###

    def _begin_outer_iteration(self, world_active: wp.array[wp.bool], recycle: bool) -> None:
        """Restart the Anderson samples of a new splitting iteration."""
        if self.anderson is not None:
            self.anderson.begin_outer_iteration(world_active, recycle=recycle)

    def _prepare_weights(self, inverse_weight: wp.array[mat66f]) -> ProjectionWeights:
        """Return the weights of the projection kernels; :meth:`_prepare_blocks` fills the twist responses."""
        p = self.problem_data
        weights = ProjectionWeights()
        weights.inverse_weight = inverse_weight
        weights.box_response = p.box_rows.response
        weights.contact_response = p.contact_rows.response
        regularization = self.contact_proximal_regularization
        weights.proximal_weight = regularization / (1.0 + regularization)
        if self.contact_proximal_target is not None:
            weights.contact_world = p.contact_rows.world
            weights.contact_proximal_target = self.contact_proximal_target
            weights.iteration_count = self.iteration_count
            weights.proximal_iterations = self.contact_proximal_target_iterations
        return weights

    def _prepare_blocks(self, inverse_weight, occupancy, box_color, contact_color, smoothing_occupancy, world_failed):
        """Prepare the twist responses, the split and smoothing local blocks, and the unsplit residual blocks.

        The smoothing blocks are prepared with ``smoothing_occupancy``, or skipped when it is ``None``.
        """
        p = self.problem_data
        smoothing = smoothing_occupancy is not None
        if p.box_rows.capacity > 0:
            rows = p.box_rows
            wp.launch(
                _prepare_box_blocks,
                dim=rows.capacity,
                inputs=[
                    rows.world,
                    rows.local,
                    rows.world_count,
                    box_color,
                    rows.body_a,
                    rows.body_b,
                    rows.jacobian_a,
                    rows.jacobian_b,
                    inverse_weight,
                    occupancy,
                    smoothing_occupancy,
                ],
                outputs=[
                    rows.response,
                    self._data.box_delassus,
                    self._data.box_smoothing_delassus if smoothing else None,
                    rows.physical_delassus,
                    world_failed,
                ],
                device=self.device,
            )
        if p.contact_rows.capacity == 0:
            return
        rows = p.contact_rows
        if self._data.spatial_blocks is None:
            wp.launch(
                _prepare_contact_blocks,
                dim=rows.capacity,
                inputs=[
                    rows.world,
                    rows.local,
                    rows.world_count,
                    contact_color,
                    rows.body_a,
                    rows.body_b,
                    rows.jacobian_a,
                    rows.jacobian_b,
                    rows.bias,
                    rows.friction,
                    rows.normal_compliance,
                    inverse_weight,
                    occupancy,
                    smoothing_occupancy,
                ],
                outputs=[
                    rows.response,
                    self._data.contact_delassus,
                    self._data.contact_smoothing_delassus if smoothing else None,
                    rows.physical_delassus,
                    world_failed,
                ],
                device=self.device,
            )
            if self.contact_proximal_regularization > 0.0:
                blocks = [self._data.contact_delassus]
                if smoothing:
                    blocks.append(self._data.contact_smoothing_delassus)
                for block in blocks:
                    wp.launch(
                        _regularize_contact_solve_blocks,
                        dim=rows.capacity,
                        inputs=[rows.world, rows.local, rows.world_count, self.contact_proximal_regularization],
                        outputs=[block],
                        device=self.device,
                    )
            return
        # Spatial contacts apply the inverse weights directly
        self._prepare_spatial_blocks(inverse_weight, occupancy, contact_color, self._data.spatial_blocks, world_failed)
        if smoothing:
            self._prepare_spatial_blocks(
                inverse_weight, smoothing_occupancy, None, self._data.spatial_smoothing_blocks, world_failed
            )
        wp.launch(
            _prepare_physical_spatial_contacts,
            dim=rows.capacity,
            inputs=[
                rows.world,
                rows.local,
                rows.world_count,
                rows.body_a,
                rows.body_b,
                rows.jacobian_a,
                rows.jacobian_b,
                rows.frame,
                rows.normal_compliance,
                inverse_weight,
            ],
            outputs=[rows.physical_delassus],
            device=self.device,
        )

    def _prepare_spatial_blocks(self, inverse_weight, occupancy, contact_color, spatial_blocks, world_failed):
        rows = self.problem_data.contact_rows
        wp.launch(
            _prepare_spatial_contacts,
            dim=rows.capacity,
            inputs=[
                rows.world,
                rows.local,
                rows.world_count,
                contact_color,
                rows.body_a,
                rows.body_b,
                rows.jacobian_a,
                rows.jacobian_b,
                rows.frame,
                rows.friction,
                rows.angular_friction,
                rows.normal_compliance,
                occupancy,
                inverse_weight,
                self.contact_proximal_regularization,
            ],
            outputs=[
                spatial_blocks.delassus,
                spatial_blocks.eigenvectors,
                spatial_blocks.eigenvalues,
                world_failed,
            ],
            device=self.device,
        )

    def _warmstart(self, world_active, weights, world_failed) -> None:
        p = self.problem_data
        if p.box_rows.capacity > 0:
            wp.launch(
                _warmstart_box_rows,
                dim=p.box_rows.capacity,
                inputs=[
                    p.box_rows.world,
                    p.box_rows.local,
                    p.box_rows.world_count,
                    p.box_rows.body_a,
                    p.box_rows.body_b,
                    p.box_rows.jacobian_a,
                    p.box_rows.jacobian_b,
                    p.box_rows.reaction,
                    world_active,
                    world_failed,
                    weights,
                ],
                outputs=[self._data.twist_delta],
                device=self.device,
            )
        if p.contact_rows.capacity == 0:
            return
        rows = p.contact_rows
        if self._data.spatial_blocks is not None:
            wp.launch(
                _warmstart_spatial_contacts,
                dim=rows.capacity,
                inputs=[
                    rows.world,
                    rows.local,
                    rows.world_count,
                    rows.body_a,
                    rows.body_b,
                    rows.jacobian_a,
                    rows.jacobian_b,
                    rows.frame,
                    rows.friction,
                    rows.angular_friction,
                    world_active,
                    world_failed,
                    weights,
                ],
                outputs=[rows.reaction, rows.angular_reaction, self._data.twist_delta],
                device=self.device,
            )
        else:
            wp.launch(
                _warmstart_contacts,
                dim=p.contact_rows.capacity,
                inputs=[
                    p.contact_rows.world,
                    p.contact_rows.local,
                    p.contact_rows.world_count,
                    p.contact_rows.body_a,
                    p.contact_rows.body_b,
                    p.contact_rows.jacobian_a,
                    p.contact_rows.jacobian_b,
                    p.contact_rows.reaction,
                    world_active,
                    world_failed,
                    weights,
                ],
                outputs=[self._data.twist_delta],
                device=self.device,
            )

    def _sweep(self, color, world_active, weights, projected_twist, world_failed, body_world, smoothing=False) -> None:
        p = self.problem_data
        if self._worker_count == 0:
            return
        colored = self.coloring is not None and not smoothing
        box = self._data.coloring.box if colored else None
        contact = self._data.coloring.contact if colored else None
        spatial = self._data.spatial_smoothing_blocks if smoothing else self._data.spatial_blocks
        wp.launch(
            make_sweep_kernel(spatial is not None, gather=self._gather is not None),
            dim=self._worker_count,
            inputs=[
                self._worker_count,
                color,
                box.order if colored else None,
                box.color_offset if colored else None,
                box.color_count if colored else None,
                p.box_rows.world,
                p.box_rows.local,
                p.box_rows.world_count,
                p.box_rows.body_a,
                p.box_rows.body_b,
                p.box_rows.jacobian_a,
                p.box_rows.jacobian_b,
                p.box_rows.bias,
                p.box_rows.lower,
                p.box_rows.upper,
                self._data.box_smoothing_delassus if smoothing else self._data.box_delassus,
                contact.order if colored else None,
                contact.color_offset if colored else None,
                contact.color_count if colored else None,
                p.contact_rows.world,
                p.contact_rows.local,
                p.contact_rows.world_count,
                p.contact_rows.body_a,
                p.contact_rows.body_b,
                p.contact_rows.jacobian_a,
                p.contact_rows.jacobian_b,
                p.contact_rows.bias,
                p.contact_rows.friction,
                self._data.contact_smoothing_delassus if smoothing else self._data.contact_delassus,
                p.contact_rows.normal_compliance,
                p.contact_rows.restitution,
                p.contact_rows.frame,
                p.contact_rows.angular_friction,
                spatial.delassus if spatial is not None else None,
                spatial.eigenvectors if spatial is not None else None,
                spatial.eigenvalues if spatial is not None else None,
                world_active,
                weights,
                self._data.coloring.occupancy if colored else p.body_incidence,
                projected_twist,
            ],
            outputs=[
                p.box_rows.reaction,
                p.contact_rows.reaction,
                p.contact_rows.angular_reaction,
                self._gather.box if self._gather is not None else self._data.twist_delta,
                self._gather.contact if self._gather is not None else self._data.twist_delta,
                world_failed,
            ],
            device=self.device,
            block_dim=_SWEEP_BLOCK_DIM,
        )
        if self._gather is None:
            self._apply(body_world, world_active, world_failed, projected_twist)
        else:
            wp.launch(
                _gather_sweep,
                dim=p.num_bodies,
                inputs=[body_world, world_active, world_failed, self._gather.offsets, self._gather.sides],
                outputs=[self._gather.deltas, projected_twist],
                device=self.device,
            )

    def _apply(self, body_world, world_active, world_failed, projected_twist) -> None:
        wp.launch(
            _apply_twist_delta,
            dim=projected_twist.shape[0],
            inputs=[body_world, world_active, world_failed],
            outputs=[self._data.twist_delta, projected_twist],
            device=self.device,
        )

    def _project_by_world(self, iterations, recycle, world_active, weights, projected_twist, world_failed) -> None:
        p = self.problem_data
        coloring = self._data.coloring
        spatial = self._data.spatial_blocks
        smoothing = self._data.spatial_smoothing_blocks
        acceleration_state = NoAccelerationState()
        if self.anderson is not None:
            acceleration_state = self.anderson.world_state
        elif self.nesterov is not None:
            acceleration_state = self.nesterov.row_state
        wp.launch(
            make_project_by_world_kernel(
                spatial is not None, self.coloring is not None, self._acceleration, p.max_world_body_count
            ),
            dim=(p.num_worlds, self._world_block_dim),
            block_dim=self._world_block_dim,
            inputs=[
                iterations,
                self.color_count,
                recycle,
                p.world_body_offset,
                p.world_body_count,
                p.box_rows.capacity,
                p.box_rows.world_offset,
                p.box_rows.world_count,
                p.box_rows.body_a,
                p.box_rows.body_b,
                p.box_rows.jacobian_a,
                p.box_rows.jacobian_b,
                p.box_rows.bias,
                p.box_rows.lower,
                p.box_rows.upper,
                self._data.box_delassus,
                self._data.box_smoothing_delassus,
                p.contact_rows.world_offset,
                p.contact_rows.world_count,
                p.contact_rows.body_a,
                p.contact_rows.body_b,
                p.contact_rows.jacobian_a,
                p.contact_rows.jacobian_b,
                p.contact_rows.bias,
                p.contact_rows.friction,
                self._data.contact_delassus,
                self._data.contact_smoothing_delassus,
                p.contact_rows.normal_compliance,
                p.contact_rows.restitution,
                p.contact_rows.frame,
                p.contact_rows.angular_friction,
                spatial.delassus if spatial is not None else None,
                spatial.eigenvectors if spatial is not None else None,
                spatial.eigenvalues if spatial is not None else None,
                smoothing.delassus if smoothing is not None else None,
                smoothing.eigenvectors if smoothing is not None else None,
                smoothing.eigenvalues if smoothing is not None else None,
                acceleration_state,
                coloring.world_color_count if coloring is not None else None,
                coloring.world_color_box_count if coloring is not None else None,
                coloring.world_order if coloring is not None else None,
                coloring.occupancy if coloring is not None else None,
                p.body_incidence,
                world_active,
                weights,
            ],
            outputs=[
                p.box_rows.reaction,
                p.contact_rows.reaction,
                p.contact_rows.angular_reaction,
                projected_twist,
                self._data.twist_delta,
                world_failed,
            ],
            device=self.device,
        )
