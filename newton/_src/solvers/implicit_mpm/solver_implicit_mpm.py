# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Implicit MPM solver."""

from __future__ import annotations

import dataclasses
import math
import operator
import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from functools import cache, wraps
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import warp as wp
import warp.fem as fem
import warp.sparse as wps

import newton

from ...core.types import override
from ...exceptions import NewtonDeprecationWarning
from ...geometry.particle_surface import ParticleSurface
from ...sim import ModelFlags, StateFlags
from ..coupled.interface import CouplingInterface
from ..solver import SolverBase
from .density_measurement import (
    critical_offset_values,
    deformed_particle_volumes,
    drop_shielded_contacts,
    feedback_offset_values,
    make_free_box_mask_kernel,
    make_grid_capacity_kernel,
    make_grid_readback_kernel,
    make_grid_volume_kernel,
    make_particle_capacity_kernel,
    make_particle_volume_kernel,
    make_shielded_contact_kernel,
    point_density_offset,
)
from .implicit_mpm_model import ImplicitMPMModel
from .particle_surface_colliders import extrapolate_surface_sdf_into_colliders
from .rasterized_collisions import (
    Collider,
    PicContactMotion,
    build_rigidity_operator,
    collider_distance_reflect,
    collider_query_distance,
    interpolate_collider_normals,
    particle_collider_penetration,
    particle_contact_gap,
    point_contact_radii,
    prioritize_pic_contacts,
    project_outside_collider,
    rasterize_collider,
    recover_node_penetration,
    speculative_stop_distance,
    stabilize_collider_velocity,
)
from .render_grains import sample_render_grains, update_render_grains
from .solve_rheology import CollisionData, MomentumData, RheologyData, YieldParamVec, solve_rheology

if TYPE_CHECKING:
    from .particle_streaming import CachedParticleStreaming, ParticleStreaming

__all__ = ["SolverImplicitMPM"]

from .implicit_mpm_solver_kernels import (
    EPSILON,
    GIMP_MIN_OVERLAP_FRACTION,
    INFINITY,
    NODE_KEY_SENTINEL,
    YIELD_PARAM_LENGTH,
    YieldMomentVec,
    _rebuild_capacity,
    add_critical_strain_offset,
    advect_particles,
    allocate_by_voxels,
    average_elastic_parameters,
    build_active_particle_mask,
    collision_weight_field,
    compact_particle_indices,
    compliance_form,
    compute_bounds,
    compute_color_offsets,
    compute_lattice_node_keys,
    compute_nodal_diagonalization,
    count_particle_working_set,
    expand_particle_pages,
    fill_uniform_color_block_indices,
    free_velocity,
    gather_particle_working_set,
    gather_point_dof_values,
    gather_sorted_node_values,
    gimp_domain_corners,
    gimp_half_size,
    gimp_store_point_stress,
    inertial_delassus_scale,
    integrate_active_fraction,
    integrate_elastic_parameters,
    integrate_fraction,
    integrate_gimp_point_stress,
    integrate_mass,
    integrate_particle_scalar,
    integrate_particle_stress,
    integrate_transformed_yield_parameters,
    integrate_velocity,
    integrate_velocity_apic,
    integrate_yield_parameters,
    inverse_scale_sym_tensor,
    inverse_scale_vector,
    invert_point_particle_indices,
    load_values_by_lattice_key,
    make_cell_color_kernel,
    make_contact_cell_keys_kernel,
    make_discontinuous_color_block_indices_kernel,
    make_dynamic_color_block_indices_kernel,
    make_inverse_rotate_vectors,
    make_rotate_vectors,
    mark_active_cells,
    mark_active_cells_by_environment,
    mass_form,
    mat13,
    mat31,
    mat66,
    node_color,
    record_volume_rebuild_status,
    reset_mpm_collider_history,
    reset_mpm_grid_warmstart,
    reset_mpm_particle_history,
    reset_mpm_point_warmstart,
    reset_particle_values,
    reset_values_by_lattice_key,
    restore_particle_quadrature_indices,
    rotate_matrix_columns,
    rotate_matrix_rows,
    scatter_field_dof_values,
    scatter_particle_cell_indices,
    scatter_point_dof_values,
    strain_delta_form,
    strain_rhs,
    transfer_gimp_impulses,
    update_particle_frames,
    update_particle_page_mask,
    update_particle_strains,
    voxel_coordinates,
)


def _as_2d_array(array, shape, dtype):
    return wp.array(
        data=None,
        ptr=array.ptr,
        capacity=array.capacity,
        device=array.device,
        shape=shape,
        dtype=dtype,
        grad=None if array.grad is None else _as_2d_array(array.grad, shape, dtype),
    )


def _sparse_grid_rebuild_error(status: int) -> RuntimeError:
    capacity_flags = (
        (wp.Volume.REBUILD_VOXEL_CAPACITY_EXCEEDED, "active voxels"),
        (wp.Volume.REBUILD_LEAF_CAPACITY_EXCEEDED, "leaf nodes"),
        (wp.Volume.REBUILD_LOWER_CAPACITY_EXCEEDED, "lower internal nodes"),
        (wp.Volume.REBUILD_UPPER_CAPACITY_EXCEEDED, "upper internal nodes"),
    )
    exceeded = [name for flag, name in capacity_flags if status & flag]
    if exceeded:
        details = ", ".join(exceeded)
        suggestions = []
        if status & wp.Volume.REBUILD_VOXEL_CAPACITY_EXCEEDED:
            suggestions.append("increase Config.max_active_cell_count")
        if status & wp.Volume.REBUILD_LEAF_CAPACITY_EXCEEDED:
            suggestions.append("set or increase Config.max_leaf_node_count")
        if status & wp.Volume.REBUILD_LOWER_CAPACITY_EXCEEDED:
            suggestions.append("set or increase Config.max_lower_node_count")
        if status & wp.Volume.REBUILD_UPPER_CAPACITY_EXCEEDED:
            suggestions.append("set or increase Config.max_upper_node_count")
        if status & (
            wp.Volume.REBUILD_LEAF_CAPACITY_EXCEEDED
            | wp.Volume.REBUILD_LOWER_CAPACITY_EXCEEDED
            | wp.Volume.REBUILD_UPPER_CAPACITY_EXCEEDED
        ):
            suggestions.append("reduce the active grid's spatial spread")
        suggestion = " or ".join(suggestions)
        return RuntimeError(
            f"Implicit MPM sparse grid rebuild capacity was exceeded for {details} (status {status}). "
            f"To avoid overflow, {suggestion}."
        )
    return RuntimeError(f"Implicit MPM sparse grid rebuild failed with status {status}.")


@wp.kernel(enable_backward=False)
def _clear_sparse_grid_rebuild_status_masked(
    world_mask: wp.array[wp.bool],
    status: wp.array[wp.uint32],
    accumulated_status: wp.array[wp.uint32],
    particle_overflow: wp.array[int],
    working_membership: wp.array[int],
    step_status: wp.array[wp.uint32],
    step_valid: wp.array[int],
    topology_invalid: wp.array[int],
):
    for world in range(world_mask.shape[0]):
        if world_mask[world]:
            status[0] = wp.uint32(0)
            accumulated_status[0] = wp.uint32(0)
            if particle_overflow:
                particle_overflow[0] = 0
            if working_membership:
                # One invalid entry forces exact membership reconstruction on
                # the next step, even if the rejected population is unchanged.
                working_membership[0] = -1
            step_status[0] = wp.uint32(0)
            step_valid[0] = 1
            topology_invalid[0] = 1
            return


def _validate_sparse_grid_node_capacity(name: str, value: int) -> int:
    """Validate one optional NanoVDB hierarchy capacity."""
    if isinstance(value, bool):
        raise ValueError(f"Config.{name} must be -1 or a positive integer, got {value!r}.")
    try:
        capacity = operator.index(value)
    except TypeError as error:
        raise ValueError(f"Config.{name} must be -1 or a positive integer, got {value!r}.") from error
    if capacity != -1 and not 0 < capacity <= np.iinfo(np.uint32).max:
        raise ValueError(
            f"Config.{name} must be -1 or a positive integer no greater than {np.iinfo(np.uint32).max}, got {capacity}."
        )
    return capacity


def _parse_grid_basis_name(basis_str: str) -> tuple[str, int, bool]:
    """Parse and validate Newton's compact grid-basis spelling."""
    match = re.fullmatch(r"([BQSP])([0-9]+)(d?)", basis_str)
    if match is None:
        raise ValueError(
            f"Unsupported basis: {basis_str}. Expected format: B<degree>[d], Q<degree>[d], "
            "S<degree>[d], P0, or P<positive-degree>d."
        )

    basis_type, degree_text, discontinuous_suffix = match.groups()
    degree = int(degree_text)
    discontinuous = degree == 0 or discontinuous_suffix == "d"
    if basis_type == "P" and not discontinuous:
        raise ValueError(f"Unsupported basis: {basis_str}. Non-conforming polynomial (P) bases must be discontinuous.")
    return basis_type, degree, discontinuous


def _make_grid_basis_space(grid: fem.Geometry, basis_str: str, family: fem.Polynomial | None = None):
    basis_type, degree, discontinuous = _parse_grid_basis_name(basis_str)

    if basis_type == "B":
        element_basis = fem.ElementBasis.BSPLINE
    elif basis_type == "Q":
        element_basis = fem.ElementBasis.LAGRANGE
    elif basis_type == "S":
        element_basis = fem.ElementBasis.SERENDIPITY
    elif basis_type == "P":
        element_basis = fem.ElementBasis.NONCONFORMING_POLYNOMIAL

    return fem.make_polynomial_basis_space(
        grid, degree=degree, element_basis=element_basis, family=family, discontinuous=discontinuous
    )


def _deprecate_config_positional_arguments(cls):
    """Preserve legacy dataclass initialization while warning on positional options."""
    init = cls.__init__

    @wraps(init)
    def wrapper(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if args:
            warnings.warn(
                "Passing positional arguments to SolverImplicitMPM.Config() is deprecated. "
                "Pass these arguments as keyword arguments instead.",
                NewtonDeprecationWarning,
                stacklevel=2,
            )

    cls.__init__ = wrapper
    return cls


def _recovery_time(time: float | None, name: str) -> float | None:
    """Validate a recovery time constant, ``None`` to disable."""
    if time is None:
        return None
    time = float(time)
    if not math.isfinite(time) or time <= 0.0:
        raise ValueError(f"{name} must be None or finite and positive")
    return time


def _recovery_fraction(time: float, dt: float) -> float:
    """Fraction of an error corrected over one step of ``dt`` with exponential decay over ``time``."""
    return -math.expm1(-dt / time)


class _CompactPicQuadrature(fem.PicQuadrature):
    """Fixed-capacity evaluations retaining original particle quadrature IDs."""

    def __init__(self, *args, particle_indices: wp.array[int], particle_count: int, **kwargs):
        super().__init__(*args, **kwargs)
        # Warp finalizes coordinates and measures using compact IDs first. FEM
        # explicitly permits point IDs and evaluation IDs to have different ranges.
        wp.launch(
            restore_particle_quadrature_indices,
            dim=self.cell_particle_indices.shape[0],
            inputs=[particle_indices, self.cell_particle_indices, particle_count],
            device=particle_indices.device,
        )
        self._unique_point_count = particle_count

    @property
    def name(self):
        return f"Compact_{super().name}"


class _ParticleWorkingSet:
    """Persistent buffers for a bounded standard-PIC evaluation pool."""

    def __init__(self, particle_count: int, capacity: int, separate_worlds: bool, device: wp.Device, page_size: int):
        self.page_size = page_size
        self.mask = wp.full(particle_count, -1, dtype=int, device=device)
        self.changed = wp.ones(1, dtype=int, device=device)
        page_count = (particle_count + page_size - 1) // page_size if page_size else 0
        self.page_mask = wp.full(page_count, -1, dtype=int, device=device) if page_size else None
        self.pages = wp.empty(capacity // page_size, dtype=int, device=device) if page_size else None
        self.offsets = wp.empty(page_count if page_size else particle_count, dtype=int, device=device)
        self.indices = wp.full(capacity, -1, dtype=int, device=device)
        self.positions = wp.zeros(capacity, dtype=wp.vec3, device=device)
        self.flags = wp.zeros(capacity, dtype=int, device=device)
        self.volumes = wp.zeros(capacity, dtype=float, device=device)
        self.environments = wp.zeros(capacity, dtype=int, device=device) if separate_worlds else None
        self.particle_cells = wp.empty(particle_count, dtype=int, device=device)
        self.count = wp.zeros(1, dtype=int, device=device)
        self.overflow = wp.zeros(1, dtype=int, device=device)


def _make_pic_basis_space(pic: fem.PicQuadrature, basis_str: str):
    try:
        max_points_per_cell = int(basis_str[3:])
    except ValueError:
        max_points_per_cell = -1

    if max_points_per_cell < 0 and wp.get_device().is_capturing:
        raise RuntimeError("Uncapped 'pic' requires a host read; use an explicit 'picN' limit for graph capture.")

    return fem.PointBasisSpace(pic, max_nodes_per_element=max_points_per_cell, use_evaluation_point_index=True)


def _make_topology_mask_kernel(grid: fem.Geometry, separate_worlds: bool):
    lookup = grid.cell_lookup

    @fem.cache.dynamic_kernel(suffix=(grid.name, separate_worlds))
    def mark(
        arg: grid.CellArg,
        positions: wp.array[wp.vec3],
        flags: wp.array[int],
        environments: wp.array[int],
        mask: wp.array[int],
        changed: wp.array[int],
    ):
        p = wp.tid()
        x = positions[p]
        if flags[p] & newton.ParticleFlags.ACTIVE and wp.isfinite(x[0]) and wp.isfinite(x[1]) and wp.isfinite(x[2]):
            if wp.static(isinstance(grid, fem.Nanogrid)):
                uvw = wp.volume_world_to_index(arg.cell_grid, x) + wp.vec3(0.5)
                ijk = wp.vec3i(int(wp.floor(uvw[0])), int(wp.floor(uvw[1])), int(wp.floor(uvw[2])))
                if wp.static(separate_worlds):
                    ijk += arg.env_offsets[environments[p]]
                cell = wp.volume_lookup_index(arg.cell_grid, ijk[0], ijk[1], ijk[2])
                if wp.static(separate_worlds):
                    if cell != fem.NULL_ELEMENT_INDEX and arg.cell_env[cell] != environments[p]:
                        cell = fem.NULL_ELEMENT_INDEX
            else:
                if wp.static(separate_worlds):
                    sample = lookup(arg, x, environments[p])
                else:
                    sample = lookup(arg, x)
                cell = sample.element_index
            if cell == fem.NULL_ELEMENT_INDEX:
                wp.atomic_max(changed, 0, 1)
            else:
                wp.atomic_max(mask, cell, 1)

    return mark


@wp.kernel(enable_backward=False)
def _compare_topology_masks(current: wp.array[int], previous: wp.array[int], changed: wp.array[int]):
    cell = wp.tid()
    if current[cell] != previous[cell]:
        wp.atomic_max(changed, 0, 1)


def _capture_cached(condition, operation):
    # Eager setup does not need a scalar download to select a cache branch.
    if condition.device.is_capturing and wp.is_conditional_graph_supported():
        wp.capture_if(condition, operation)
    else:
        operation()


class _UnsupportedConditionalAllocations(ValueError):
    """The installed Warp rejects allocation nodes in conditional graph bodies."""


@cache
def _require_conditional_allocations(device_alias: str) -> None:
    """Validate optional Warp allocation support once per device, before building guarded graphs."""
    device = wp.get_device(device_alias)
    condition = wp.ones(1, dtype=int, device=device)
    try:
        with wp.ScopedCapture(device=device, force_module_load=False):
            wp.capture_if(condition, lambda: wp.zeros(1, device=device))
    except RuntimeError as error:
        if str(error) not in (
            "Conditional body graph contains an unsupported operation (memory allocation)",
            "Conditional body graph contains an unsupported operation (memory deallocation)",
        ):
            raise
        raise _UnsupportedConditionalAllocations(
            "Guarded MPM requires a Warp build supporting allocations in conditional graph callbacks "
            "(NVIDIA/warp#2269). The setup capability check failed."
        ) from error


@wp.kernel(enable_backward=False)
def _record_step_validity(
    grid_status: wp.array[wp.uint32],
    grid_history: wp.array[wp.uint32],
    overflow: wp.array[int],
    status: wp.array[wp.uint32],
    valid: wp.array[int],
):
    value = wp.uint32(0)
    if grid_status:
        value |= grid_status[0]
    if grid_history:
        value |= grid_history[0]
    if overflow and overflow[0] != 0:
        value |= wp.uint32(1) << wp.uint32(31)
    status[0] |= value
    valid[0] = int(status[0] == wp.uint32(0))


@wp.kernel(enable_backward=False)
def _detect_working_membership(
    positions: wp.array[wp.vec3], flags: wp.array[int], mask: wp.array[int], changed: wp.array[int]
):
    i = wp.tid()
    x = positions[i]
    active = int(
        (flags[i] & newton.ParticleFlags.ACTIVE) != 0 and wp.isfinite(x[0]) and wp.isfinite(x[1]) and wp.isfinite(x[2])
    )
    if mask[i] != active:
        wp.atomic_max(changed, 0, 1)
    mask[i] = active


_RheologySolverName = Literal[
    "auto",
    "gs",
    "gauss-seidel",
    "gs-soa",
    "gauss-seidel-soa",
    "gs-batched",
    "gauss-seidel-batched",
    "jacobi",
    "cg",
    "conjugate-gradient",
    "cr",
    "conjugate-residual",
    "gmres",
    "generalized-minimal-residual",
]
_MPMVelocityBasisName = Literal["Q1", "B2", "B3"]
# Python typing cannot express the accepted ``"pic"`` / ``"picN"`` basis family.
_MPMColliderBasisName = Literal["Q1", "S2", "pic", "pic8", "pic27"] | str
_MPMStrainBasisName = Literal["P0", "P1d", "Q1", "Q1d", "pic", "pic8", "pic27"] | str


def _resolve_solver_spec(
    solver: _RheologySolverName | Sequence[_RheologySolverName], velocity_basis: str
) -> tuple[str, ...]:
    solvers = (solver,) if isinstance(solver, str) else tuple(solver)
    if len(solvers) == 0:
        raise ValueError("Solver sequence must contain at least one solver.")

    def resolve_auto(solver_name: _RheologySolverName) -> str:
        if solver_name == "auto":
            return "gs-batched" if velocity_basis in ("B2", "B3") else "gs"
        return solver_name

    return tuple(resolve_auto(solver_name) for solver_name in solvers)


class ImplicitMPMScratchpad:
    """Per-step spaces, fields, and temporaries for the implicit MPM solver."""

    def __init__(self):
        self.grid = None
        self.particle_cells = None
        self.contact_pic = None
        self.collision_pic = None
        self.density_pic = None
        self.pic_domain_element_indices = False
        self.gimp_particle_contact_nodes = None
        self.gimp_domain_corners = None

        self.velocity_test = None
        self.velocity_trial = None
        self.fraction_test = None

        self.sym_strain_test = None
        self.sym_strain_trial = None
        self.divergence_test = None
        self.divergence_trial = None
        self.fraction_field = None
        self.elastic_parameters_field = None

        self.plastic_strain_delta_field = None
        self.elastic_strain_delta_field = None
        self.strain_yield_parameters_field = None
        self.strain_yield_parameters_test = None
        self.strain_basis_transform_field = None

        self.strain_matrix = wps.bsr_zeros(0, 0, mat13)
        self.transposed_strain_matrix = wps.bsr_zeros(0, 0, mat31)

        self.compliance_matrix = wps.bsr_zeros(0, 0, mat66)
        self.velocity_node_particle_volume = None
        self.velocity_node_elastic_parameters = None

        self.color_offsets = None
        self.color_indices = None

        self.inv_mass_matrix = None

        self.collider_fraction_test = None

        self.collider_normal_field = None
        self.collider_distance_field = None

        self.collider_velocity = None
        self.collider_friction = None
        self.collider_adhesion = None

        self.collider_matrix = wps.bsr_zeros(0, 0, block_type=float)
        self.transposed_collider_matrix = wps.bsr_zeros(0, 0, block_type=float)

        self.strain_node_particle_volume = None
        self.delassus_scale = None
        self.strain_basis_transform = None
        self.strain_stress_transform = None
        self.critical_strain_offset = None

        self.collider_total_volumes = None
        self.collider_node_volume = None

        self.velocity_environment_offsets = None
        self.collider_environment_offsets = None
        self.strain_environment_offsets = None
        self._topology_changed = None
        self._persistent_colors = False

    def rebuild_function_spaces(
        self,
        pic: fem.PicQuadrature,
        velocity_basis_str: str,
        strain_basis_str: str,
        collider_basis_str: str,
        max_cell_count: int,
        environment_first: bool,
        temporary_store: fem.TemporaryStore,
        contact_pic: fem.PicQuadrature | None = None,
        topology_changed: wp.array | None = None,
    ):
        """Define velocity and strain function spaces over the given geometry."""

        self.domain = pic.domain
        self._topology_changed = topology_changed

        use_pic_collider_basis = collider_basis_str[:3] == "pic"
        use_pic_strain_basis = strain_basis_str[:3] == "pic"

        # The rebuildable sparse grid (like the fixed grid) reuses the same geometry object
        # across steps, so refresh retained topologies before rebuilding their partitions.
        if self.domain.geometry is not self.grid:
            self.grid = self.domain.geometry

            # Define function spaces: linear (Q1) for velocity and volume fraction,
            # zero or first order for pressure
            self._velocity_basis = _make_grid_basis_space(self.grid, velocity_basis_str)

            if not use_pic_strain_basis:
                family = fem.Polynomial.GAUSS_LEGENDRE if strain_basis_str == "Q1d" else None
                self._strain_basis = _make_grid_basis_space(self.grid, strain_basis_str, family=family)

            if not use_pic_collider_basis:
                self._collision_basis = _make_grid_basis_space(
                    self.grid, collider_basis_str, family=fem.Polynomial.EQUISPACED_CLOSED
                )
        else:
            topologies = {id(self._velocity_basis.topology): self._velocity_basis.topology}
            if not use_pic_strain_basis:
                topologies[id(self._strain_basis.topology)] = self._strain_basis.topology
            if not use_pic_collider_basis:
                topologies[id(self._collision_basis.topology)] = self._collision_basis.topology
            for topology in topologies.values():
                if hasattr(topology, "rebuild"):
                    if topology_changed is None:
                        topology.rebuild()
                    else:
                        _capture_cached(topology_changed, topology.rebuild)

        # Point-based basis space needs to be rebuilt even when the geo does not change
        if use_pic_strain_basis:
            self._strain_basis = _make_pic_basis_space(pic, strain_basis_str)
        if use_pic_collider_basis:
            self.collision_pic = contact_pic if contact_pic is not None else pic
            self._collision_basis = _make_pic_basis_space(self.collision_pic, collider_basis_str)

        self._create_velocity_function_space(temporary_store, max_cell_count, environment_first)
        self._create_collider_function_space(temporary_store, max_cell_count, environment_first)
        self._create_strain_function_space(temporary_store, max_cell_count, environment_first)

    def _create_velocity_function_space(
        self, temporary_store: fem.TemporaryStore, max_cell_count: int, environment_first: bool
    ):
        """Create velocity and fraction spaces and their partition/restriction."""
        if self._topology_changed is not None and self.velocity_test is not None:
            self._refresh_grid_space(self._vel_space_restriction, temporary_store)
            return
        domain = self.domain

        velocity_space = fem.make_collocated_function_space(self._velocity_basis, dtype=wp.vec3)

        # overly conservative
        max_vel_node_count = (
            velocity_space.topology.MAX_NODES_PER_ELEMENT * max_cell_count if max_cell_count >= 0 else -1
        )

        vel_space_partition = fem.make_space_partition(
            space_topology=velocity_space.topology,
            geometry_partition=domain.geometry_partition,
            with_halo=False,
            max_node_count=max_vel_node_count,
            environment_first=environment_first,
            temporary_store=temporary_store,
        )
        vel_space_restriction = fem.make_space_restriction(
            space_partition=vel_space_partition, domain=domain, temporary_store=temporary_store
        )

        self._velocity_space = velocity_space
        self._vel_space_restriction = vel_space_restriction
        self.velocity_environment_offsets = vel_space_partition.env_offsets if environment_first else None

    def _create_collider_function_space(
        self, temporary_store: fem.TemporaryStore, max_cell_count: int, environment_first: bool
    ):
        """Create collider function space and its partition/restriction."""
        if self._topology_changed is not None and self.collider_fraction_test is not None:
            self._refresh_grid_space(self._collision_space_restriction, temporary_store)
            return

        if self._velocity_basis == self._collision_basis:
            self._collision_space = self._velocity_space
            self._collision_space_restriction = self._vel_space_restriction
            self.collider_environment_offsets = self.velocity_environment_offsets
            return

        domain = self.domain

        collision_space = fem.make_collocated_function_space(self._collision_basis, dtype=wp.vec3)

        if isinstance(collision_space.basis, fem.PointBasisSpace):
            max_collision_node_count = collision_space.node_count()
        else:
            # overly conservative
            max_collision_node_count = (
                collision_space.topology.MAX_NODES_PER_ELEMENT * domain.element_count() if max_cell_count >= 0 else -1
            )

        collision_space_partition = fem.make_space_partition(
            space_topology=collision_space.topology,
            geometry_partition=domain.geometry_partition,
            with_halo=False,
            max_node_count=max_collision_node_count,
            environment_first=environment_first,
            temporary_store=temporary_store,
        )
        collision_space_restriction = fem.make_space_restriction(
            space_partition=collision_space_partition, domain=domain, temporary_store=temporary_store
        )

        self._collision_space = collision_space
        self._collision_space_restriction = collision_space_restriction
        self.collider_environment_offsets = collision_space_partition.env_offsets if environment_first else None

    def _create_strain_function_space(
        self, temporary_store: fem.TemporaryStore, max_cell_count: int, environment_first: bool
    ):
        """Create symmetric strain space (P0 or Q1) and its partition/restriction."""
        if self._topology_changed is not None and self.sym_strain_test is not None:
            self._refresh_grid_space(self._strain_space_restriction, temporary_store)
            return
        domain = self.domain

        sym_strain_space = fem.make_collocated_function_space(
            self._strain_basis,
            dof_mapper=fem.SymmetricTensorMapper(dtype=wp.mat33, mapping=fem.SymmetricTensorMapper.Mapping.DB16),
        )

        max_strain_node_count = (
            sym_strain_space.topology.MAX_NODES_PER_ELEMENT * max_cell_count if max_cell_count >= 0 else -1
        )

        strain_space_partition = fem.make_space_partition(
            space_topology=sym_strain_space.topology,
            geometry_partition=domain.geometry_partition,
            with_halo=False,
            max_node_count=max_strain_node_count,
            environment_first=environment_first,
            temporary_store=temporary_store,
        )

        strain_space_restriction = fem.make_space_restriction(
            space_partition=strain_space_partition, domain=domain, temporary_store=temporary_store
        )

        self._sym_strain_space = sym_strain_space
        self._strain_space_restriction = strain_space_restriction
        self.strain_environment_offsets = strain_space_partition.env_offsets if environment_first else None

    def _refresh_grid_space(self, restriction: fem.SpaceRestriction, temporary_store: fem.TemporaryStore):
        # Capacity-bounded FEM rebuilds retain their output buffers. Keeping the
        # owner alive makes both branches of a captured step use the same arrays.
        def rebuild():
            restriction.space_partition.rebuild(device=self._topology_changed.device, temporary_store=temporary_store)
            restriction.rebuild(device=self._topology_changed.device, temporary_store=temporary_store)

        _capture_cached(self._topology_changed, rebuild)

    def require_velocity_space_fields(self, has_compliant_particles: bool):
        velocity_basis = self._velocity_basis
        velocity_space = self._velocity_space
        vel_space_restriction = self._vel_space_restriction
        domain = vel_space_restriction.domain
        vel_space_partition = vel_space_restriction.space_partition

        reuse_partition = (
            self.velocity_test is not None
            and self.velocity_test.space_restriction.space_partition == vel_space_partition
        )
        if has_compliant_particles and (
            self.elastic_parameters_field is None
            or self.elastic_parameters_field.space_partition != vel_space_partition
        ):
            elastic_parameters_space = fem.make_collocated_function_space(velocity_basis, dtype=wp.vec3)
            if self.elastic_parameters_field is None:
                self.elastic_parameters_field = elastic_parameters_space.make_field(space_partition=vel_space_partition)
            else:
                self.elastic_parameters_field.rebind(elastic_parameters_space, vel_space_partition)
        if reuse_partition:
            return

        fraction_space = fem.make_collocated_function_space(velocity_basis, dtype=float)

        # test, trial and discrete fields
        if self.velocity_test is None:
            self.velocity_test = fem.make_test(velocity_space, domain=domain, space_restriction=vel_space_restriction)
            self.fraction_test = fem.make_test(fraction_space, space_restriction=vel_space_restriction)

            self.velocity_trial = fem.make_trial(velocity_space, domain=domain, space_partition=vel_space_partition)
            self.fraction_trial = fem.make_trial(fraction_space, domain=domain, space_partition=vel_space_partition)

            self.fraction_field = fem.make_discrete_field(fraction_space, space_partition=vel_space_partition)

        else:
            self.velocity_test.rebind(velocity_space, vel_space_restriction)
            self.fraction_test.rebind(fraction_space, vel_space_restriction)

            self.velocity_trial.rebind(velocity_space, vel_space_partition, domain)
            self.fraction_trial.rebind(fraction_space, vel_space_partition, domain)
            self.fraction_field.rebind(fraction_space, vel_space_partition)

        self.velocity_field = velocity_space.make_field(space_partition=vel_space_partition)

    def require_collision_space_fields(self):
        collision_basis = self._collision_basis
        collision_space = self._collision_space
        collision_space_restriction = self._collision_space_restriction
        domain = collision_space_restriction.domain
        collision_space_partition = collision_space_restriction.space_partition

        if (
            self.collider_fraction_test is not None
            and self.collider_fraction_test.space_restriction.space_partition == collision_space_partition
        ):
            return
        collider_fraction_space = fem.make_collocated_function_space(collision_basis, dtype=float)

        # test, trial and discrete fields
        if self.collider_fraction_test is None:
            self.collider_fraction_test = fem.make_test(
                collider_fraction_space, space_restriction=collision_space_restriction
            )
            self.collider_distance_field = collider_fraction_space.make_field(space_partition=collision_space_partition)

            self.collider_velocity_field = collision_space.make_field(space_partition=collision_space_partition)
            self.collider_normal_field = collision_space.make_field(space_partition=collision_space_partition)

            self.background_impulse_field = fem.UniformField(domain, wp.vec3(0.0))
        else:
            self.collider_fraction_test.rebind(collider_fraction_space, collision_space_restriction)
            self.collider_distance_field.rebind(collider_fraction_space, collision_space_partition)

            self.collider_velocity_field.rebind(collision_space, collision_space_partition)
            self.collider_normal_field.rebind(collision_space, collision_space_partition)

            self.background_impulse_field.domain = domain

        self.impulse_field = collision_space.make_field(space_partition=collision_space_partition)
        self.collider_position_field = collision_space.make_field(space_partition=collision_space_partition)
        self.collider_ids = wp.empty(collision_space_partition.node_count(), dtype=int)

    def require_strain_space_fields(self, transform_basis: bool):
        """Ensure strain-space fields exist and match current spaces."""
        strain_basis = self._strain_basis
        sym_strain_space = self._sym_strain_space
        strain_space_restriction = self._strain_space_restriction
        domain = strain_space_restriction.domain
        strain_space_partition = strain_space_restriction.space_partition

        if (
            self.sym_strain_test is not None
            and self.sym_strain_test.space_restriction.space_partition == strain_space_partition
        ):
            return

        divergence_space = fem.make_collocated_function_space(strain_basis, dtype=float)
        strain_yield_parameters_space = fem.make_collocated_function_space(strain_basis, dtype=YieldParamVec)
        if transform_basis:
            mode_space = fem.make_collocated_function_space(
                strain_basis, dtype=wp.types.vector(length=self.strain_nodes_per_element, dtype=wp.float32)
            )
            if self.strain_basis_transform_field is None:
                self.strain_basis_transform_field = mode_space.make_field(space_partition=strain_space_partition)
            else:
                self.strain_basis_transform_field.rebind(mode_space, strain_space_partition)
        strain_yield_parameters_test_space = fem.make_collocated_function_space(strain_basis, dtype=YieldMomentVec)

        if self.sym_strain_test is None:
            self.sym_strain_test = fem.make_test(sym_strain_space, space_restriction=strain_space_restriction)
            self.divergence_test = fem.make_test(divergence_space, space_restriction=strain_space_restriction)
            self.strain_yield_parameters_test = fem.make_test(
                strain_yield_parameters_test_space, space_restriction=strain_space_restriction
            )
            self.sym_strain_trial = fem.make_trial(
                sym_strain_space, domain=domain, space_partition=strain_space_partition
            )
            self.divergence_trial = fem.make_trial(
                divergence_space, domain=domain, space_partition=strain_space_partition
            )

            self.elastic_strain_delta_field = sym_strain_space.make_field(space_partition=strain_space_partition)
            self.plastic_strain_delta_field = sym_strain_space.make_field(space_partition=strain_space_partition)
            self.strain_yield_parameters_field = strain_yield_parameters_space.make_field(
                space_partition=strain_space_partition
            )

            self.background_stress_field = fem.UniformField(domain, wp.mat33(0.0))
        else:
            self.sym_strain_test.rebind(sym_strain_space, strain_space_restriction)
            self.divergence_test.rebind(divergence_space, strain_space_restriction)
            self.strain_yield_parameters_test.rebind(strain_yield_parameters_test_space, strain_space_restriction)

            self.sym_strain_trial.rebind(sym_strain_space, strain_space_partition, domain)
            self.divergence_trial.rebind(divergence_space, strain_space_partition, domain)

            self.elastic_strain_delta_field.rebind(sym_strain_space, strain_space_partition)
            self.plastic_strain_delta_field.rebind(sym_strain_space, strain_space_partition)
            self.strain_yield_parameters_field.rebind(strain_yield_parameters_space, strain_space_partition)

            self.background_stress_field.domain = domain

        self.stress_field = sym_strain_space.make_field(space_partition=strain_space_partition)

    @property
    def collider_node_count(self) -> int:
        return self._collision_space_restriction.space_partition.node_count()

    @property
    def velocity_node_count(self) -> int:
        return self._vel_space_restriction.space_partition.node_count()

    @property
    def velocity_nodes_per_element(self) -> int:
        return self._vel_space_restriction.space_partition.space_topology.MAX_NODES_PER_ELEMENT

    @property
    def strain_node_count(self) -> int:
        return self._strain_space_restriction.space_partition.node_count()

    @property
    def strain_nodes_per_element(self) -> int:
        return self._strain_space_restriction.space_partition.space_topology.MAX_NODES_PER_ELEMENT

    def allocate_temporaries(
        self,
        collider_count: int,
        has_compliant_bodies: bool,
        has_compliance: bool,
        has_critical_offset: bool,
        max_colors: int,
        temporary_store: fem.TemporaryStore,
    ):
        """Allocate transient arrays sized to current grid and options."""
        vel_node_count = self.velocity_node_count
        collider_node_count = self.collider_node_count
        strain_node_count = self.strain_node_count

        self.inv_mass_matrix = fem.borrow_temporary(temporary_store, shape=(vel_node_count,), dtype=float)

        self.collider_velocity = fem.borrow_temporary(temporary_store, shape=(collider_node_count,), dtype=wp.vec3)
        self.collider_friction = fem.borrow_temporary(temporary_store, shape=(collider_node_count,), dtype=float)
        self.collider_adhesion = fem.borrow_temporary(temporary_store, shape=(collider_node_count,), dtype=float)
        self.collider_node_volume = fem.borrow_temporary(temporary_store, shape=collider_node_count, dtype=float)

        self.strain_node_particle_volume = fem.borrow_temporary(temporary_store, shape=strain_node_count, dtype=float)
        self.unilateral_strain_offset = fem.borrow_temporary(temporary_store, shape=strain_node_count, dtype=float)

        wps.bsr_set_zero(self.strain_matrix, rows_of_blocks=strain_node_count, cols_of_blocks=vel_node_count)

        if has_compliance:
            # The elasticity system may be skipped by a conditional graph node, whose body
            # cannot allocate: reserve its outputs and the compliance matrix storage here.
            self.velocity_node_particle_volume = fem.borrow_temporary(
                temporary_store, shape=vel_node_count, dtype=float
            )
            self.velocity_node_elastic_parameters = fem.borrow_temporary(
                temporary_store, shape=vel_node_count, dtype=wp.vec3
            )
            compliance_capacity = (
                self._strain_space_restriction.total_node_element_count() * self.strain_nodes_per_element
            )
            wps.bsr_set_zero(
                self.compliance_matrix,
                rows_of_blocks=strain_node_count,
                cols_of_blocks=strain_node_count,
                topology="padded",
                row_capacity=0,
                nnz_capacity=compliance_capacity,
            )
        else:
            wps.bsr_set_zero(self.compliance_matrix, rows_of_blocks=strain_node_count, cols_of_blocks=strain_node_count)

        if has_critical_offset:
            self.critical_strain_offset = fem.borrow_temporary(temporary_store, shape=strain_node_count, dtype=float)

        if has_compliant_bodies:
            self.collider_total_volumes = fem.borrow_temporary(temporary_store, shape=collider_count, dtype=float)

        if max_colors > 0:
            # Cell-based coloring sorts one entry per partition cell, and cells without
            # particles make that count exceed the particle-based strain node count.
            partition_cell_count = self._strain_space_restriction.space_partition.geo_partition.cell_count()
            color_block_capacity = max(strain_node_count, partition_cell_count)
            self._persistent_colors = self._topology_changed is not None
            if self._persistent_colors:
                if self.color_indices is None:
                    self.color_indices = wp.empty((2, color_block_capacity), dtype=int)
                    self.color_offsets = wp.empty(max_colors + 1, dtype=int)
            else:
                self.color_indices = fem.borrow_temporary(temporary_store, shape=(2, color_block_capacity), dtype=int)
                self.color_offsets = fem.borrow_temporary(temporary_store, shape=max_colors + 1, dtype=int)

        if self.contact_pic is not None:
            self.gimp_particle_contact_nodes = fem.borrow_temporary(
                temporary_store, shape=self.particle_cells.shape[0], dtype=int
            )

    def release_temporaries(self):
        """Release previously allocated temporaries to the store."""
        self.inv_mass_matrix.release()
        self.collider_velocity.release()
        self.collider_friction.release()
        self.collider_adhesion.release()
        self.collider_node_volume.release()
        self.strain_node_particle_volume.release()
        self.unilateral_strain_offset.release()

        if self.critical_strain_offset is not None:
            self.critical_strain_offset.release()
            self.critical_strain_offset = None

        if self.collider_total_volumes is not None:
            self.collider_total_volumes.release()

        if self.velocity_node_particle_volume is not None:
            self.velocity_node_particle_volume.release()
            self.velocity_node_elastic_parameters.release()
            self.velocity_node_particle_volume = None
            self.velocity_node_elastic_parameters = None

        if self.color_indices is not None and not self._persistent_colors:
            self.color_indices.release()
            self.color_offsets.release()

        if self.gimp_particle_contact_nodes is not None:
            self.gimp_particle_contact_nodes.release()
        if self.gimp_domain_corners is not None:
            for array in self.gimp_domain_corners:
                if array is not None:
                    array.release()


class LastStepData:
    """Persistent solver state preserved across time steps.

    Separate from ImplicitMPMScratchpad which is rebuilt when the grid changes.
    Stores warmstart fields for the iterative solver and previous body transforms
    for finite-difference velocity computation.
    """

    def __init__(self):
        self.ws_impulse_field = None  # Warmstart for collision impulses
        self.ws_stress_field = None  # Warmstart for stress field
        self.body_q_prev = None  # Previous body transforms for finite-difference velocities
        self.gimp_stress = None
        self.gimp_warmstart_state = None
        # Grid collider impulses keyed by lattice node, for grids rebuilt in place
        self.impulse_keys = None
        self.impulse_nodes = None
        self.impulse_values = None

    def require_keyed_impulses(self, node_count: int, device: wp.Device):
        """Allocate sorted lattice keys and impulses for ``node_count`` collider nodes."""
        if self.impulse_values is None or self.impulse_values.shape[0] != node_count:
            self.impulse_keys = wp.full(2 * node_count, NODE_KEY_SENTINEL, dtype=wp.int64, device=device)
            self.impulse_nodes = wp.empty(2 * node_count, dtype=int, device=device)
            self.impulse_values = wp.zeros(node_count, dtype=wp.vec3, device=device)

    def require_gimp_stress_fields(self, particle_count: int, device: wp.Device):
        """Allocate persistent stress history for each particle's cell overlaps."""
        if self.gimp_stress is None:
            self.gimp_stress = (
                wp.zeros((particle_count, 8), dtype=wp.mat33, device=device),
                wp.zeros((particle_count, 8), dtype=float, device=device),
                wp.zeros((particle_count, 8), dtype=wp.vec3, device=device),
            )

    def _ws_stress_space(self, scratch: ImplicitMPMScratchpad, smoothed: bool):
        sym_strain_space = scratch.sym_strain_test.space
        if isinstance(sym_strain_space.basis, fem.PointBasisSpace) or not smoothed:
            return sym_strain_space
        else:
            return fem.make_polynomial_space(scratch.grid, degree=1, dof_mapper=sym_strain_space.dof_mapper)

    def require_strain_space_fields(
        self, scratch: ImplicitMPMScratchpad, smoothed: bool, particle_count: int | None = None
    ):
        """Ensure strain-space fields exist and match current spaces."""
        if self.ws_stress_field is None:
            self.ws_stress_field = self._ws_stress_space(scratch, smoothed).make_field()
            if particle_count is not None and isinstance(self.ws_stress_field.space.basis, fem.PointBasisSpace):
                # Point warm starts are stored by original particle ID, rather
                # than the compact field's cell-sorted evaluation-node ID.
                self.ws_stress_field.dof_values = wp.zeros(particle_count, dtype=self.ws_stress_field.dof_dtype)

    def rebind_strain_space_fields(self, scratch: ImplicitMPMScratchpad, smoothed: bool):
        if self.ws_stress_field.geometry != scratch.sym_strain_test.space.geometry:
            ws_stress_space = self._ws_stress_space(scratch, smoothed)
            self.ws_stress_field.rebind(
                space=ws_stress_space,
                space_partition=fem.make_space_partition(
                    space_topology=ws_stress_space.topology, geometry_partition=None
                ),
            )

    def require_collision_space_fields(self, scratch: ImplicitMPMScratchpad, particle_count: int | None = None):
        """Ensure collision-space fields exist and match current spaces."""
        if self.ws_impulse_field is None:
            self.ws_impulse_field = scratch.impulse_field.space.make_field()
            if particle_count is not None and isinstance(self.ws_impulse_field.space.basis, fem.PointBasisSpace):
                self.ws_impulse_field.dof_values = wp.zeros(particle_count, dtype=self.ws_impulse_field.dof_dtype)

    def rebind_collision_space_fields(self, scratch: ImplicitMPMScratchpad):
        if self.ws_impulse_field.geometry != scratch.impulse_field.space.geometry:
            self.ws_impulse_field.rebind(
                space=scratch.impulse_field.space,
                space_partition=fem.make_space_partition(
                    space_topology=scratch.impulse_field.space.topology,
                    geometry_partition=None,
                ),
            )

    def require_collider_previous_position(self, collider_body_q: wp.array | None):
        if collider_body_q is None:
            self.body_q_prev = None
        elif self.body_q_prev is None or self.body_q_prev.shape != collider_body_q.shape:
            self.body_q_prev = wp.clone(collider_body_q)

    def save_collider_current_position(
        self,
        collider_body_q: wp.array[wp.transform] | None,
        body_world: wp.array[wp.int32] | None = None,
        world_mask: wp.array[wp.bool] | None = None,
        world_count: int | None = None,
    ):
        had_previous = self.body_q_prev is not None and (
            collider_body_q is None or self.body_q_prev.shape == collider_body_q.shape
        )
        self.require_collider_previous_position(collider_body_q)
        if collider_body_q is not None:
            if world_mask is None or body_world is None or not had_previous:
                self.body_q_prev.assign(collider_body_q)
            else:
                if world_count is None:
                    raise ValueError("world_count is required with world_mask.")
                wp.launch(
                    reset_mpm_collider_history,
                    dim=collider_body_q.shape[0],
                    inputs=[body_world, world_mask, world_count, collider_body_q, self.body_q_prev],
                    device=collider_body_q.device,
                )


class SolverImplicitMPM(SolverBase, CouplingInterface):
    """Implicit MPM solver for granular and elasto-plastic materials.

    Implements an implicit Material Point Method (MPM) algorithm roughly
    following [1], extended with a GPU-friendly rheology solver supporting
    pressure-dependent yield (Drucker-Prager), viscosity, dilatancy, and
    isotropic hardening/softening.

    This variant is particularly well-suited for very stiff materials and
    the fully inelastic limit. It is less versatile than traditional explicit
    MPM but offers unconditional stability with respect to the time step.

    Call :meth:`register_custom_attributes` on your :class:`~newton.ModelBuilder`
    before building the model to enable the MPM-specific per-particle material
    parameters and state variables (e.g. ``mpm:young_modulus``,
    ``mpm:friction``, ``mpm:particle_elastic_strain``).

    Multi-world models retain the shared FEM topology by default. Set
    :attr:`Config.separate_worlds` to use an independent FEM environment for
    each world. In isolated mode, every MPM particle must belong to a local
    world and particles must be stored contiguously by world. World-local
    colliders affect only that world; global static colliders and global
    colliders backed by kinematic bodies affect every world, while global
    colliders backed by dynamic bodies are rejected.

    A sparse grid is rebuildable when :attr:`Config.max_active_cell_count` is
    positive, :attr:`Config.grid_padding` is zero, and the strain and collider
    bases support rebuilding. Every velocity basis supports rebuilding; the
    ``"B2"`` and ``"B3"`` bases reserve 64 velocity nodes per active cell,
    compared with 8 for ``"Q1"``. Cell and node capacities are totals across
    all FEM environments, and resolved capacities must satisfy
    ``upper <= lower <= leaf <= active``.

    Outer graph capture requires CUDA, an enabled memory pool, conditional
    graph support, ``enable_timers=False``, positive active-cell capacity, and
    either a fixed or rebuildable sparse grid. Construction creates persistent
    capture resources internally. Run an uncaptured warm-up step for rheology
    modes that build an inner graph lazily, and keep model topology, solver
    configuration, captured buffers, and step arguments fixed across replays.
    Keep :meth:`reset` outside capture and call
    :meth:`check_sparse_grid_rebuild_status` after replay to report
    sparse-grid capacity failures.

    [1] https://doi.org/10.1145/2897824.2925877

    Args:
        model: The model to simulate.
        config: Solver configuration. See :class:`SolverImplicitMPM.Config`.
        temporary_store: Optional Warp FEM temporary store for reusing scratch
            allocations across steps.
        verbose: If True, enable verbose solver output. If False, suppress details. If None, enable verbose output when
            ``wp.config.log_level`` is configured for debug logging.
        enable_timers: Enable per-section wall-clock timings. This must be
            ``False`` when :meth:`step` is recorded in an outer graph
            because section timers synchronize the device.

    Raises:
        ValueError: If an isolated multi-world model contains global MPM
            particles, particle world IDs outside ``[-1, model.world_count)``,
            or particles that are not stored contiguously by world.
    """

    @_deprecate_config_positional_arguments
    @dataclass
    class Config:
        """Configuration for :class:`SolverImplicitMPM`.

        .. deprecated:: 1.9

            Passing configuration options positionally is deprecated. Use keyword
            arguments, for example ``Config(max_iterations=100)``.

        Per-particle properties can be configured using custom attributes on the Model.
        See :meth:`SolverImplicitMPM.register_custom_attributes` for details.
        """

        # numerics
        max_iterations: int = 250
        """Maximum number of iterations for the rheology solver."""
        tolerance: float = 1.0e-4
        """Tolerance for the rheology solver."""
        carry_residual_strain: Literal["none", "unconverged", "sampled"] = "none"
        """Residual strain carried into the elastic strain, beyond the strain consistent with the solved stress.

        ``"none"`` updates the elastic strain from the solved stress only.
        ``"unconverged"`` uses the kinematic strain increment minus the plastic strain
        increment at each strain-basis node, which adds the flow-rule residual left
        by an unconverged solve. ``"sampled"`` samples ``dt * grad(v)`` minus the
        plastic strain increment at each particle, which also keeps the strain that
        the strain basis cannot represent.

        With ``"none"``, soft materials relax when solves stop at ``max_iterations``.
        The residual modes keep that strain but can destabilize stiff materials at
        low iteration counts. Use ``"none"`` for stiff materials and ``"unconverged"`` for
        compliant elastic materials.

        .. experimental::

            The residual strain modes may change without prior notice.
        """
        solver: _RheologySolverName | Sequence[_RheologySolverName] = "auto"
        """Solver to use for the rheology solver. ``"auto"`` selects ``"gs"``
        for Q1 velocity basis and ``"gs-batched"`` for higher-order bases
        (B2, B3).  Accepted values: ``"auto"``, ``"gs"`` (or
        ``"gauss-seidel"``), ``"gs-soa"`` (or ``"gauss-seidel-soa"``),
        ``"gs-batched"`` (or ``"gauss-seidel-batched"``), ``"jacobi"``,
        ``"conjugate-gradient"`` (or ``"cg"``), ``"conjugate-residual"``
        (or ``"cr"``), ``"generalized-minimal-residual"`` (or ``"gmres"``).
        Pass an ordered sequence to warmstart solvers left-to-right, e.g.
        ``("conjugate-residual", "gauss-seidel")`` or
        ``("conjugate-gradient", "jacobi", "gauss-seidel")``."""
        warmstart_mode: Literal["none", "auto", "particles", "grid", "smoothed"] = "auto"
        """Warmstart mode to use for the rheology solver.

        ``"auto"`` uses particle-backed stress for rebuildable sparse grids
        and ``P1d``/``Q1d`` strain bases, and grid-backed stress otherwise.
        Grid-backed ``"grid"`` and ``"smoothed"`` modes are not supported for
        rebuildable sparse grids because their topology changes in place.
        """
        collider_velocity_mode: Literal["forward", "backward"] = "forward"
        """Collider velocity computation mode. ``'forward'`` uses the current velocity,
        ``'backward'`` uses the previous timestep position. Proxy bodies with a finite collider mass
        (:attr:`~newton.BodyFlags.PROXY`) use their integrated ``body_qd`` in both modes."""

        reuse_grid_topology: bool = dataclass_field(default=False, kw_only=True)
        """Opt into guarded device runtime and unchanged grid-structure reuse.

        Required by :meth:`set_particle_sleeping` and :meth:`set_particle_working_set`.
        Exact GPU occupancy checks invalidate the cache; current particle
        assignments, weights, contacts and material values still update.
        Supported on CUDA rebuildable sparse grids with standard PIC,
        grid-based strain/contact bases and no gradients. Other modes rebuild.
        This experimental runtime option has no USD representation.
        """

        # grid
        voxel_size: float = 0.1
        """Size of the grid voxels."""
        grid_type: Literal["sparse", "dense", "fixed"] = "sparse"
        """Type of grid to use.

        A capacity-bounded ``"sparse"`` grid is rebuilt in place. Dense grids
        read dynamic bounds on the host.
        """
        grid_padding: int = 0
        """Number of empty cells to add around particles when allocating the grid."""
        max_active_cell_count: int = -1
        """Maximum number of active grid cells across all worlds.

        A positive value reserves persistent sparse-grid capacity and bounds
        active subsets of dense and fixed grids.
        ``-1`` retains per-step sparse-grid allocation and uses exact active
        counts elsewhere. Call :meth:`check_sparse_grid_rebuild_status` after
        graph replay to detect sparse-grid overflow.
        """
        max_leaf_node_count: int = -1
        """Maximum NanoVDB leaf-node count across all worlds.

        This independently bounds leaf topology for a rebuildable sparse grid.
        ``-1`` reserves one leaf per :attr:`max_active_cell_count`, which is the
        worst case for arbitrarily scattered active cells. Set an explicit
        value only when application-level spatial bounds guarantee a tighter
        limit. All node-capacity settings are validated at construction but
        used only for rebuildable sparse grids.
        """
        max_lower_node_count: int = -1
        """Maximum NanoVDB lower internal-node count across all worlds.

        ``-1`` estimates the initial packed topology and reserves 16 times its
        lower-node count, capped by the resolved leaf-node capacity. An
        explicit value budgets spatial-spread headroom independently from
        active cells. Only used for rebuildable sparse grids.
        """
        max_upper_node_count: int = -1
        """Maximum NanoVDB upper internal-node count across all worlds.

        ``-1`` estimates the initial packed topology and reserves 16 times its
        upper-node count, capped by the resolved lower-node capacity. Upper
        nodes cover regions 4096 voxels wide and are substantially larger than
        lower or leaf nodes, so applications with known spatial bounds can use
        this field to budget them explicitly. Only used for rebuildable sparse
        grids.
        """
        transfer_scheme: Literal["apic", "pic"] = "apic"
        """Transfer scheme to use for particle-grid transfers."""
        integration_scheme: Literal["pic", "gimp"] = "pic"
        """Integration scheme controlling shape-function support.

        GIMP integrates each particle's cube-shaped domain over its grid-cell
        overlaps. The domain edge is capped at one voxel; all support cells
        participate in transfers and particle stress warmstarts. Particle contacts
        sample velocity at particle centers with the velocity basis weights.
        """

        # material / background
        critical_fraction: float = 0.0
        """Packing fraction below which cohesion is disabled and recompression is allowed.

        Each particle compares its measured packing with the available space
        outside colliders, both from :attr:`critical_fraction_measurement`.
        Underfilled material may recompress under external forces without
        an attractive correction.
        """
        air_drag: float = 1.0
        """Numerical drag for the background air."""
        enable_compliance: bool = dataclasses.field(default=True, kw_only=True)
        """Build the elasticity system for compliant particles (``mpm:young_modulus`` below 1e12 Pa).

        The system is assembled only in steps where an active particle is
        compliant, also within a captured CUDA graph. Set to ``False`` to treat
        every particle as rigid and not reserve the elasticity system's memory.
        With ``False``, ``mpm:young_modulus`` and ``mpm:poisson_ratio`` are
        ignored, even if they change at runtime.
        """

        # experimental
        gs_colored_contacts: bool | None = None
        """Solve particle contacts inside the strain-cell Gauss-Seidel color loop.

        Requires discontinuous grid strain, particle contacts, and GS or GS-SOA as the
        only rheology solver; sequences such as ``("cr", "gs")`` use the existing contact
        solver. By default (``None``), enable this for supported configurations and use
        the existing contact solver otherwise. Set ``False`` to opt out; ``True`` raises
        :class:`ValueError` for unsupported configurations.
        Reuses the strain-cell coloring for the selected
        velocity basis. With GIMP, contacts remain at particle centers and use
        velocity-basis weights; material transfers still integrate particle-cell overlaps.
        Dynamic collider velocities are updated once after each full color sweep.

        .. experimental::

            Cell-local contact solver ordering may change.
        """
        collider_recovery_time: float | None = dataclass_field(default=None, kw_only=True)
        """Time constant of collider penetration recovery [s].

        Each step adds an outward normal target velocity of
        ``(1 - exp(-dt / time)) * penetration / dt`` to collider contacts, so
        penetration decays over about this time whatever the step size.
        ``None`` disables penetration recovery; 0.1 s is a reasonable starting
        value. Particle collider bases (``"pic"`` and ``"picN"``) take the
        penetration of each contact's particle surface. Grid collider bases
        take, at each node, the average depth of the particle centers it
        carries inside colliders, weighted by particle volume and the
        nonnegative part of the node shape function.

        .. experimental::

            Collider recovery may change without prior notice.
        """
        volume_recovery_time: float | None = dataclass_field(default=None, kw_only=True)
        """Time constant of particle overpacking recovery [s].

        Each step adds the nonpositive offset
        ``(1 - exp(-dt / time)) * min(target * available / measured - 1, 0)``
        to the divergence constraint, the volumetric strain that would bring the
        measured particle volume fraction back to :attr:`volume_recovery_target`
        times the space left free by colliders, with fractions from
        :attr:`volume_recovery_measurement`. The strain quadrature samples the
        offsets like the elastic strain, so they vary continuously as particles
        move. Overfilled regions produce negative offsets, requesting expansion.
        Underfilled regions, such as free surfaces, receive no correction.
        ``None`` disables this feedback; 0.1 s is a reasonable starting value.

        .. experimental::

            Density-based divergence feedback may change without prior notice.
        """
        volume_recovery_target: float = dataclass_field(default=1.0, kw_only=True)
        """Packing fraction restored by :attr:`volume_recovery_time`.

        Particle volumes are ``(2 * radius)**3``, so particles spaced closer
        than their diameter fill more than the available space at rest; set
        the target to their rest packing fraction to keep such material from
        expanding. Values slightly above one leave room for measurement noise
        in disordered packings. Must be positive.

        .. experimental::

            Density-based divergence feedback may change without prior notice.
        """
        volume_recovery_measurement: Literal["grid", "particle"] = dataclass_field(default="grid", kw_only=True)
        """Measurement of the packing fractions for :attr:`volume_recovery_time`.

        Each particle contributes its deformed volume, the reference volume
        times ``det(F_e)`` of its elastic deformation gradient. The measured
        fraction and the available fraction, the part of the same kernel
        outside colliders, use matching kernels, so packed material reads
        full against walls. ``"grid"`` deposits volumes into cells with
        quadratic B-splines and reads them back linearly at each particle,
        averaging over about two voxels. ``"particle"`` sums neighbor volumes
        with a cubic B-spline of one voxel radius around each particle, which
        keeps the band that reads as loose at free surfaces thin, at the cost
        of a neighbor search and a slight overestimate in disordered packings.

        .. experimental::

            Density measurements may change without prior notice.
        """
        critical_fraction_measurement: Literal["grid", "particle"] = dataclass_field(default="particle", kw_only=True)
        """Measurement of the packing fractions for :attr:`critical_fraction`.

        Accepts the measurements of :attr:`volume_recovery_measurement`. The
        default ``"particle"`` keeps free surfaces from reading as loose over
        a thick band, which would let them recompress without friction.

        .. experimental::

            Density measurements may change without prior notice.
        """
        collider_winding_number: bool = dataclass_field(default=False, kw_only=True)
        """Sign collider distances with generalized winding numbers.

        Default collider meshes are then built with winding-number support, and planes become slabs below their
        surface. Shapes merged into one collider mesh, such as boxes resting on the ground, are then signed as their
        union. Custom collider meshes use winding numbers when built with ``support_winding_number=True``, which
        requires them to be closed; other custom meshes keep the default sign.
        """
        collider_normal_from_sdf_gradient: bool = False
        """Compute collider normals from the signed-distance gradient rather than the closest point.

        Normals come from a quadratic B-spline reconstruction of the collider distance sampled
        at the cell vertices, so they turn smoothly around concave and convex collider edges,
        such as the seams between assembled boxes. Nodes of the B-spline stencil behind a
        contact's tangent plane contribute their depth below that plane, which keeps the
        reconstructed distance at or below the exact one, also across walls thinner than a
        cell. Particle collider bases (``"pic"`` and ``"picN"``) also take their gap from this
        reconstruction; grid collider bases keep the exact distance at their nodes.
        """
        collider_contact_shielding: bool = dataclass_field(default=True, kw_only=True)
        """Deactivate particle collider contacts that another particle shields from the collider.

        Applies to particle collider bases (``"pic"`` and ``"picN"``). A contact is shielded when
        another particle lies on its closing path, between it and the collider, which then takes
        the contact first. Resting contacts and contacts approaching faster than their gap allows
        within the step stay active. Shielding removes most contacts behind the first particle
        layer of piles and pools, which shortens the contact solve.
        """
        collider_basis: _MPMColliderBasisName = "S2"
        """Collider basis function. Defaults to ``"S2"``; pass ``"Q1"``
        to restore the previous trilinear collider basis. Common values are
        ``"Q1"`` (trilinear), ``"S2"`` (quadratic serendipity), or
        ``"pic"``, ``"pic8"``, ``"pic27"``
        (particle-based with optional max points per cell). Any ``"picN"``
        form with integer ``N`` is accepted. Particle bases require an explicit
        per-cell limit for graph capture (``"picN"``).

        Particle contacts stop with their centers at the larger of their radius
        and 0.25 voxels from the surface, in the band where grid contacts
        activate, so particles near walls keep sampling the volume around them
        instead of bunching against the surface. They activate within one
        voxel of the particle surface, or within that stopping band if it is
        farther, and allow a normal approach speed up to the remaining gap
        divided by the timestep.
        """
        strain_basis: _MPMStrainBasisName = "P0"
        """Strain basis function. Common values are ``"P0"``, ``"P1d"``,
        ``"Q1"``, ``"Q1d"``, or particle-based ``"pic"``, ``"pic8"``,
        ``"pic27"``. Any ``"picN"`` form with integer ``N`` is accepted.
        Particle bases require an explicit per-cell limit (``"picN"``) for graph capture.

        Discontinuous polynomial bases use nodal mass orthogonalization.
        P1d/Q1d recover the full-cell reference basis; Q1d uses Gauss--Legendre
        reference nodes. Rank-deficient cells drop null modes and orthogonalize
        the supported subspace. Each mode is scaled so the unit field has unit
        coefficients, keeping yield bounds in physical units in partially filled
        cells. Pressure-related parameters use positive basis weights, shear
        strength uses absolute weights, and viscosity uses squared weights.

        .. experimental::

            Nodal mass orthogonalization of discontinuous strain bases may change.
        """
        velocity_basis: _MPMVelocityBasisName = "Q1"
        """Velocity basis function. Common values are ``"Q1"``, ``"B2"``,
        or ``"B3"``."""

        separate_worlds: bool = False
        """Use independent FEM environments for each world in a multi-world model.

        The default ``False`` retains the legacy shared-grid behavior. Set to
        ``True`` to isolate grid mass, momentum, stress, and collider response
        by world. Isolated multi-world models require every MPM particle to
        belong to a local world and particles to be stored contiguously by
        world. See :ref:`implicit-mpm-worlds` for how this mode interprets
        world assignment and collider ownership.

        .. experimental::

            Isolated multi-world MPM configuration and behavior may change
            without prior notice.
        """

        @classmethod
        def create_from_usd(cls, scene_prim: Any) -> SolverImplicitMPM.Config:
            """Create a solver configuration from ``NewtonMPMSceneAPI``.

            Only authored USD values override :class:`Config` defaults, so the
            Python defaults remain the source of simulator-default values.
            Authored ``-inf`` values on dimensional attributes using the USD
            simulator-default convention retain those Python defaults. Length
            values authored in stage units are converted to meters. Following
            :meth:`ModelBuilder.add_usd`, unauthored stage unit metadata is
            interpreted as one meter and one kilogram per stage unit.

            Args:
                scene_prim: A ``UsdPhysics.Scene`` prim with
                    ``NewtonMPMSceneAPI`` applied, or its typed schema object.

            Returns:
                A validated MPM solver configuration.

            Raises:
                TypeError: If ``scene_prim`` is not a USD physics scene prim.
                ValueError: If the API is absent or an authored value is invalid.
            """
            try:
                from pxr import UsdGeom, UsdPhysics
            except ImportError as error:
                raise ImportError("Creating an MPM config from USD requires usd-core.") from error

            from ...usd import utils as usd  # noqa: PLC0415

            prim = scene_prim.GetPrim() if hasattr(scene_prim, "GetPrim") else scene_prim
            if not prim or not prim.IsValid() or not prim.IsA(UsdPhysics.Scene):
                raise TypeError("scene_prim must be a valid UsdPhysics.Scene prim.")
            path = str(prim.GetPath())
            if not usd.has_applied_api_schema(prim, "NewtonMPMSceneAPI"):
                raise ValueError(f"{path}: NewtonMPMSceneAPI is not applied.")

            config = cls()

            def authored(name: str):
                attr = prim.GetAttribute(name)
                if not attr or not attr.HasAuthoredValue():
                    return None
                value = attr.Get()
                if value is None:
                    raise ValueError(f"{path}: authored attribute {name!r} has no value.")
                return value

            def finite_float(name: str, value: Any, *, minimum: float | None = None) -> float:
                try:
                    result = float(value)
                except (TypeError, ValueError) as error:
                    raise ValueError(f"{path}: {name} must be a finite number, got {value!r}.") from error
                if not math.isfinite(result) or (minimum is not None and result < minimum):
                    qualifier = f" greater than or equal to {minimum}" if minimum is not None else ""
                    raise ValueError(f"{path}: {name} must be a finite number{qualifier}, got {value!r}.")
                return result

            def requests_simulator_default(name: str, value: Any) -> bool:
                try:
                    result = float(value)
                except (TypeError, ValueError) as error:
                    raise ValueError(f"{path}: {name} must be a number, got {value!r}.") from error
                return result == float("-inf")

            def integer(name: str, value: Any, *, allow_minus_one: bool = False) -> int:
                if isinstance(value, (bool, np.bool_)):
                    raise ValueError(f"{path}: {name} must be an integer, got {value!r}.")
                try:
                    result = operator.index(value)
                except TypeError as error:
                    raise ValueError(f"{path}: {name} must be an integer, got {value!r}.") from error
                if result < 0 and not (allow_minus_one and result == -1):
                    suffix = " or -1" if allow_minus_one else ""
                    raise ValueError(f"{path}: {name} must be non-negative{suffix}, got {result}.")
                return result

            def token(name: str, value: Any, allowed: set[str]) -> str:
                result = str(value)
                if result not in allowed:
                    raise ValueError(f"{path}: {name} must be one of {sorted(allowed)}, got {result!r}.")
                return result

            value = authored("newton:maxSolverIterations")
            if value is not None:
                value = integer("newton:maxSolverIterations", value, allow_minus_one=True)
                if value == 0:
                    raise ValueError(f"{path}: newton:maxSolverIterations must be positive or -1, got 0.")
                if value != -1:
                    config.max_iterations = value

            value = authored("newton:mpm:tolerance")
            if value is not None:
                config.tolerance = finite_float("newton:mpm:tolerance", value, minimum=0.0)
                if config.tolerance == 0.0:
                    raise ValueError(f"{path}: newton:mpm:tolerance must be positive.")

            value = authored("newton:mpm:rheologySolvers")
            if value is not None:
                solvers = tuple(str(item) for item in value)
                solver_names = {
                    "auto": "auto",
                    "gauss-seidel": "gauss-seidel",
                    "gauss-seidel-soa": "gauss-seidel-soa",
                    "gauss-seidel-batched": "gauss-seidel-batched",
                    "jacobi": "jacobi",
                    "conjugate-gradient": "cg",
                    "conjugate-residual": "cr",
                    "generalized-minimal-residual": "gmres",
                }
                if not solvers or any(item not in solver_names for item in solvers):
                    raise ValueError(
                        f"{path}: newton:mpm:rheologySolvers must be a non-empty ordered array of supported tokens, "
                        f"got {solvers!r}."
                    )
                config.solver = tuple(solver_names[item] for item in solvers)

            token_fields = (
                ("newton:mpm:gridType", "grid_type", {"sparse", "dense", "fixed"}),
                ("newton:mpm:transferScheme", "transfer_scheme", {"apic", "pic"}),
                ("newton:mpm:integrationScheme", "integration_scheme", {"pic", "gimp"}),
            )
            for usd_name, field_name, allowed in token_fields:
                value = authored(usd_name)
                if value is not None:
                    setattr(config, field_name, token(usd_name, value, allowed))

            stage = prim.GetStage()
            linear_unit = (
                float(UsdGeom.GetStageMetersPerUnit(stage)) if UsdGeom.StageHasAuthoredMetersPerUnit(stage) else 1.0
            )
            if not math.isfinite(linear_unit) or linear_unit <= 0.0:
                raise ValueError(f"{path}: metersPerUnit must be finite and positive, got {linear_unit!r}.")
            mass_unit = (
                float(UsdPhysics.GetStageKilogramsPerUnit(stage))
                if UsdPhysics.StageHasAuthoredKilogramsPerUnit(stage)
                else 1.0
            )
            if not math.isfinite(mass_unit) or mass_unit <= 0.0:
                raise ValueError(f"{path}: kilogramsPerUnit must be finite and positive, got {mass_unit!r}.")
            value = authored("newton:mpm:voxelSize")
            if value is not None and not requests_simulator_default("newton:mpm:voxelSize", value):
                config.voxel_size = finite_float("newton:mpm:voxelSize", value, minimum=0.0) * linear_unit
                if not math.isfinite(config.voxel_size) or config.voxel_size <= 0.0:
                    raise ValueError(f"{path}: newton:mpm:voxelSize must convert to a finite positive SI distance.")

            value = authored("newton:mpm:gridPadding")
            if value is not None:
                config.grid_padding = integer("newton:mpm:gridPadding", value)

            value = authored("newton:mpm:maxActiveCellCount")
            if value is not None:
                try:
                    config.max_active_cell_count = _validate_sparse_grid_node_capacity("max_active_cell_count", value)
                except ValueError as error:
                    raise ValueError(f"{path}: invalid newton:mpm:maxActiveCellCount: {error}") from error

            value = authored("newton:mpm:criticalFraction")
            if value is not None:
                config.critical_fraction = finite_float("newton:mpm:criticalFraction", value, minimum=0.0)
                if config.critical_fraction > 1.0:
                    raise ValueError(f"{path}: newton:mpm:criticalFraction must not exceed 1.0.")
            value = authored("newton:mpm:airDrag")
            if value is not None and not requests_simulator_default("newton:mpm:airDrag", value):
                authored_air_drag = finite_float("newton:mpm:airDrag", value, minimum=0.0)
                config.air_drag = authored_air_drag * mass_unit
                if not math.isfinite(config.air_drag) or (authored_air_drag != 0.0 and config.air_drag == 0.0):
                    raise ValueError(f"{path}: newton:mpm:airDrag must convert to a finite, representable SI value.")

            def read_basis(prefix: str, field_name: str, allowed_types: set[str]) -> None:
                """Compose the schema's basis fields into Newton's compact basis name."""
                type_name = f"newton:mpm:{prefix}BasisType"
                order_name = f"newton:mpm:{prefix}BasisOrder"
                discontinuous_name = f"newton:mpm:{prefix}DiscontinuousBasis"
                attrs = (
                    prim.GetAttribute(type_name),
                    prim.GetAttribute(order_name),
                    prim.GetAttribute(discontinuous_name),
                )
                if not any(attr and attr.HasAuthoredValue() for attr in attrs):
                    return

                basis_type = token(
                    type_name,
                    attrs[0].Get(),
                    allowed_types,
                )
                order = integer(order_name, attrs[1].Get())
                discontinuous = attrs[2].Get()
                if not isinstance(discontinuous, (bool, np.bool_)):
                    raise ValueError(f"{path}: {discontinuous_name} must be bool, got {discontinuous!r}.")

                if basis_type == "particle":
                    # The current runtime has no USD representation for its
                    # optional picN capacity suffix. Plain "pic" is the stable
                    # particle-basis spelling; order and continuity do not apply.
                    basis = "pic"
                else:
                    if basis_type in ("bspline", "serendipity") and not 1 <= order <= 3:
                        raise ValueError(
                            f"{path}: {type_name}={basis_type!r} supports {order_name} values from 1 through 3, "
                            f"got {order}."
                        )
                    prefix_by_type = {
                        "linear": "P",
                        "trilinear": "Q",
                        "bspline": "B",
                        "serendipity": "S",
                    }
                    basis = f"{prefix_by_type[basis_type]}{order}"
                    # Degree-zero spaces are inherently discontinuous, so the
                    # authored flag only changes positive-order basis names.
                    if bool(discontinuous) and order > 0:
                        basis += "d"
                    _parse_grid_basis_name(basis)
                setattr(config, field_name, basis)

            read_basis(
                "collider",
                "collider_basis",
                {"linear", "trilinear", "bspline", "serendipity", "particle"},
            )
            read_basis("strain", "strain_basis", {"linear", "trilinear", "particle"})

            velocity_type_name = "newton:mpm:velocityBasisType"
            velocity_order_name = "newton:mpm:velocityBasisOrder"
            velocity_attrs = (
                prim.GetAttribute(velocity_type_name),
                prim.GetAttribute(velocity_order_name),
            )
            if any(attr and attr.HasAuthoredValue() for attr in velocity_attrs):
                velocity_type = token(
                    velocity_type_name,
                    velocity_attrs[0].Get(),
                    {"trilinear", "bspline"},
                )
                velocity_order = integer(velocity_order_name, velocity_attrs[1].Get())
                if not 1 <= velocity_order <= 3:
                    raise ValueError(f"{path}: {velocity_order_name} must be from 1 through 3, got {velocity_order}.")
                velocity_prefix = "Q" if velocity_type == "trilinear" else "B"
                config.velocity_basis = f"{velocity_prefix}{velocity_order}"

            return config

    @classmethod
    def register_custom_attributes(cls, builder: newton.ModelBuilder) -> None:
        """Register MPM-specific custom attributes in the 'mpm' namespace.

        This method registers particle material parameters, state variables, and shape collider materials.
        Register before :meth:`~newton.ModelBuilder.add_usd` to import the per-shape attributes as
        ``newton:mpm:collider_*`` custom USD properties; see :ref:`mpm-collider-materials`.

        Attributes registered on Model (per-particle):
            - ``mpm:young_modulus``: Young's modulus in Pa
            - ``mpm:poisson_ratio``: Poisson's ratio for elasticity
            - ``mpm:damping``: Elastic damping relaxation time in seconds
            - ``mpm:friction``: Friction coefficient
            - ``mpm:yield_pressure``: Yield pressure in Pa
            - ``mpm:tensile_yield_ratio``: Tensile yield ratio
            - ``mpm:yield_stress``: Deviatoric yield stress in Pa
            - ``mpm:hardening``: Hardening factor for plasticity
            - ``mpm:hardening_rate``: Hardening rate for plasticity
            - ``mpm:softening_rate``: Softening rate for plasticity
            - ``mpm:dilatancy``: Dilatancy factor for plasticity
            - ``mpm:viscosity``: Viscosity for plasticity [Pa·s]

        Attributes registered on Model (per-shape):
            - ``mpm:collider_margin``: Collider margin in m; a negative value (default) uses the shape margin
            - ``mpm:collider_friction``: Coulomb friction coefficient; a negative value (default) uses the shape
              friction and its friction mode
            - ``mpm:collider_adhesion``: Collider adhesion in Pa, used when the shape is a collider
              (see :meth:`setup_collider`)
            - ``mpm:collider_projection_threshold``: Collider projection threshold in m; a negative value (default)
              selects the solver default, which scales with the voxel size

        Attributes registered on State (per-particle):
            - ``mpm:particle_qd_grad``: Velocity gradient for APIC transfer
            - ``mpm:particle_elastic_strain``: Elastic deformation gradient
            - ``mpm:particle_Jp``: Determinant of plastic deformation gradient
            - ``mpm:particle_stress``: Cauchy stress tensor [Pa]
            - ``mpm:particle_transform``: Overall deformation gradient for rendering
        """
        # Per-particle material parameters
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="young_modulus",
                notify_flags=newton.ModelFlags.PARTICLE_PROPERTIES,
                frequency=newton.Model.AttributeFrequency.PARTICLE,
                assignment=newton.Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=1.0e15,
                namespace="mpm",
            )
        )
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="poisson_ratio",
                notify_flags=newton.ModelFlags.PARTICLE_PROPERTIES,
                frequency=newton.Model.AttributeFrequency.PARTICLE,
                assignment=newton.Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.3,
                namespace="mpm",
            )
        )
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="damping",
                notify_flags=newton.ModelFlags.PARTICLE_PROPERTIES,
                frequency=newton.Model.AttributeFrequency.PARTICLE,
                assignment=newton.Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="mpm",
            )
        )
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="hardening",
                notify_flags=newton.ModelFlags.PARTICLE_PROPERTIES,
                frequency=newton.Model.AttributeFrequency.PARTICLE,
                assignment=newton.Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="mpm",
            )
        )
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="friction",
                notify_flags=newton.ModelFlags.PARTICLE_PROPERTIES,
                frequency=newton.Model.AttributeFrequency.PARTICLE,
                assignment=newton.Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.5,
                namespace="mpm",
            )
        )
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="yield_pressure",
                notify_flags=newton.ModelFlags.PARTICLE_PROPERTIES,
                frequency=newton.Model.AttributeFrequency.PARTICLE,
                assignment=newton.Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=1.0e15,
                namespace="mpm",
            )
        )
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="tensile_yield_ratio",
                notify_flags=newton.ModelFlags.PARTICLE_PROPERTIES,
                frequency=newton.Model.AttributeFrequency.PARTICLE,
                assignment=newton.Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="mpm",
            )
        )
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="yield_stress",
                notify_flags=newton.ModelFlags.PARTICLE_PROPERTIES,
                frequency=newton.Model.AttributeFrequency.PARTICLE,
                assignment=newton.Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="mpm",
            )
        )
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="hardening_rate",
                notify_flags=newton.ModelFlags.PARTICLE_PROPERTIES,
                frequency=newton.Model.AttributeFrequency.PARTICLE,
                assignment=newton.Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=1.0,
                namespace="mpm",
            )
        )
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="softening_rate",
                notify_flags=newton.ModelFlags.PARTICLE_PROPERTIES,
                frequency=newton.Model.AttributeFrequency.PARTICLE,
                assignment=newton.Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=1.0,
                namespace="mpm",
            )
        )
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="dilatancy",
                notify_flags=newton.ModelFlags.PARTICLE_PROPERTIES,
                frequency=newton.Model.AttributeFrequency.PARTICLE,
                assignment=newton.Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="mpm",
            )
        )
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="viscosity",
                notify_flags=newton.ModelFlags.PARTICLE_PROPERTIES,
                frequency=newton.Model.AttributeFrequency.PARTICLE,
                assignment=newton.Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="mpm",
            )
        )

        # Per-shape collider material
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="collider_margin",
                frequency=newton.Model.AttributeFrequency.SHAPE,
                assignment=newton.Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=-1.0,
                namespace="mpm",
            )
        )
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="collider_friction",
                frequency=newton.Model.AttributeFrequency.SHAPE,
                assignment=newton.Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=-1.0,
                namespace="mpm",
            )
        )
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="collider_adhesion",
                frequency=newton.Model.AttributeFrequency.SHAPE,
                assignment=newton.Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="mpm",
            )
        )
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="collider_projection_threshold",
                frequency=newton.Model.AttributeFrequency.SHAPE,
                assignment=newton.Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=-1.0,
                namespace="mpm",
            )
        )

        # Per-particle state attributes (attached to State objects)
        identity = wp.mat33(np.eye(3))
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="particle_qd_grad",
                frequency=newton.Model.AttributeFrequency.PARTICLE,
                assignment=newton.Model.AttributeAssignment.STATE,
                dtype=wp.mat33,
                default=wp.mat33(0.0),
                namespace="mpm",
            )
        )
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="particle_elastic_strain",
                frequency=newton.Model.AttributeFrequency.PARTICLE,
                assignment=newton.Model.AttributeAssignment.STATE,
                dtype=wp.mat33,
                default=identity,
                namespace="mpm",
            )
        )
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="particle_Jp",
                frequency=newton.Model.AttributeFrequency.PARTICLE,
                assignment=newton.Model.AttributeAssignment.STATE,
                dtype=wp.float32,
                default=1.0,
                namespace="mpm",
            )
        )
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="particle_stress",
                frequency=newton.Model.AttributeFrequency.PARTICLE,
                assignment=newton.Model.AttributeAssignment.STATE,
                dtype=wp.mat33,
                default=wp.mat33(0.0),
                namespace="mpm",
            )
        )
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="particle_transform",
                frequency=newton.Model.AttributeFrequency.PARTICLE,
                assignment=newton.Model.AttributeAssignment.STATE,
                dtype=wp.mat33,
                default=identity,
                namespace="mpm",
            )
        )

    _rheology_acceleration = "nesterov"
    """Acceleration of the rheology iterations, ``"nesterov"`` or ``"none"``, see ``solve_rheology``."""

    def __init__(
        self,
        model: newton.Model,
        config: Config,
        *,
        temporary_store: fem.TemporaryStore | None = None,
        verbose: bool | None = None,
        enable_timers: bool = False,
    ):
        super().__init__(model)
        self._raise_if_kinematic_particles()
        if model._has_body_variants:
            # The collider merges every particle-colliding shape of a body at setup.
            raise NotImplementedError("SolverImplicitMPM does not support body variants.")

        self._initial_particle_count = int(model.particle_count)
        self._initial_world_count = int(model.world_count)

        if self._initial_particle_count == 0:
            raise ValueError("SolverImplicitMPM requires at least one particle.")

        self._separate_worlds = bool(config.separate_worlds and self._initial_world_count > 1)
        self._environment_count = self._initial_world_count if self._separate_worlds else 1
        self._particle_environment = model.particle_world if self._separate_worlds else None
        self._particle_world_ranges = None

        if self._separate_worlds:
            particle_world = model.particle_world.numpy()
            if np.any(particle_world < -1) or np.any(particle_world >= model.world_count):
                raise ValueError(
                    "SolverImplicitMPM found invalid MPM particle world IDs; expected values in "
                    "[-1, model.world_count)."
                )
            if np.any(particle_world == -1):
                raise ValueError(
                    "SolverImplicitMPM cannot isolate a multi-world model containing global MPM particles; "
                    "replicate the particles into each world or set Config.separate_worlds=False for legacy "
                    "coupled behavior."
                )

            world_boundaries = np.searchsorted(particle_world, np.arange(model.world_count + 1))
            particle_world_ranges = tuple((int(begin), int(end)) for begin, end in pairwise(world_boundaries))
            ranges_cover_particles = world_boundaries[0] == 0 and world_boundaries[-1] == particle_world.shape[0]
            ranges_match_worlds = all(
                np.all(particle_world[begin:end] == world) for world, (begin, end) in enumerate(particle_world_ranges)
            )
            if not ranges_cover_particles or not ranges_match_worlds:
                raise ValueError(
                    "SolverImplicitMPM requires MPM particles to be stored contiguously by world when "
                    "Config.separate_worlds=True."
                )
            self._particle_world_ranges = particle_world_ranges

        self._mpm_model = ImplicitMPMModel(model, config)
        self._particle_activity = None
        self._particle_working_set = None
        self._particle_streaming = None

        self.max_iterations = config.max_iterations
        self.tolerance = float(config.tolerance)
        if config.carry_residual_strain not in ("none", "unconverged", "sampled"):
            raise ValueError(f"Invalid carry_residual_strain: {config.carry_residual_strain}")
        self.carry_residual_strain = config.carry_residual_strain

        self.temporary_store = temporary_store
        # Pool for the elasticity assembly, which runs in a conditional graph node that
        # cannot allocate: the buffers are reserved when the solver is constructed.
        self._elasticity_temporary_store = fem.TemporaryStore()
        # Whether the current step's compliance matrix is active: a host value, or the device flag in graphs.
        self._has_compliance: bool | wp.array = False
        self.verbose = verbose if verbose is not None else wp.config.log_level <= wp.LOG_DEBUG
        self.enable_timers = enable_timers

        self._volume_recovery_time = _recovery_time(config.volume_recovery_time, "volume_recovery_time")
        self._volume_recovery_target = float(config.volume_recovery_target)
        if not math.isfinite(self._volume_recovery_target) or self._volume_recovery_target <= 0.0:
            raise ValueError("volume_recovery_target must be finite and positive")
        for name in ("volume_recovery_measurement", "critical_fraction_measurement"):
            if getattr(config, name) not in ("grid", "particle"):
                raise ValueError(f"{name} must be 'grid' or 'particle', got {getattr(config, name)!r}")
        self._volume_recovery_measurement = config.volume_recovery_measurement
        self._critical_fraction_measurement = config.critical_fraction_measurement

        self.velocity_basis = "Q1"
        self.strain_basis = config.strain_basis
        self.velocity_basis = config.velocity_basis

        self.grid_padding = config.grid_padding
        self.grid_type = config.grid_type
        self.max_active_cell_count = config.max_active_cell_count
        self.max_leaf_node_count = _validate_sparse_grid_node_capacity(
            "max_leaf_node_count", config.max_leaf_node_count
        )
        self.max_lower_node_count = _validate_sparse_grid_node_capacity(
            "max_lower_node_count", config.max_lower_node_count
        )
        self.max_upper_node_count = _validate_sparse_grid_node_capacity(
            "max_upper_node_count", config.max_upper_node_count
        )
        strain_basis = config.strain_basis
        collider_basis = config.collider_basis
        strain_rebuild_safe = strain_basis[:3] == "pic" or strain_basis in ("P0", "P1d", "Q1d", "Q1")
        collider_rebuild_safe = collider_basis[:3] == "pic" or collider_basis in ("Q1", "S2", "S3")
        self._sparse_rebuildable = (
            self.grid_type == "sparse"
            and self.max_active_cell_count > 0
            and self.grid_padding == 0
            and strain_rebuild_safe
            and collider_rebuild_safe
        )
        self._device_guarded = bool(
            config.reuse_grid_topology
            and model.device.is_cuda
            and not model.requires_grad
            and config.integration_scheme == "pic"
            and self._sparse_rebuildable
            and wp.is_conditional_graph_supported()
        )
        if self._device_guarded:
            if model.device.is_capturing:
                raise ValueError("Construct guarded MPM before CUDA graph capture.")
            if not wp.is_mempool_enabled(model.device):
                raise ValueError("Guarded MPM requires the Warp CUDA memory pool.")
            _require_conditional_allocations(model.device.alias)
        self.reuse_grid_topology = bool(
            self._device_guarded and not strain_basis.startswith("pic") and not collider_basis.startswith("pic")
        )
        self._topology_partition = None
        self._topology_mask = None
        self._topology_previous_mask = None
        self._topology_changed = wp.ones(1, dtype=int, device=model.device)
        self._topology_invalid = wp.ones(1, dtype=int, device=model.device)
        self._step_status = wp.zeros(1, dtype=wp.uint32, device=model.device)
        self._step_valid = wp.ones(1, dtype=int, device=model.device)
        self._grid_status = None
        self._grid_accumulated_status = None
        self._grid_point_mask = None
        self.solver = _resolve_solver_spec(config.solver, self.velocity_basis)
        self.coloring = any("gauss-seidel" in solver or "gs" in solver for solver in self.solver)
        self.apic = config.transfer_scheme == "apic"
        self.gimp = config.integration_scheme == "gimp"
        self.collider_normal_from_sdf_gradient = config.collider_normal_from_sdf_gradient
        self.collider_basis = config.collider_basis
        self.collider_contact_shielding = config.collider_contact_shielding
        supports_colored_contacts = (
            not self.strain_basis.startswith("pic")
            and _parse_grid_basis_name(self.strain_basis)[2]
            and self.collider_basis.startswith("pic")
            and self.solver in (("gs",), ("gauss-seidel",), ("gs-soa",), ("gauss-seidel-soa",))
        )
        self.gs_colored_contacts = (
            supports_colored_contacts if config.gs_colored_contacts is None else bool(config.gs_colored_contacts)
        )
        if self.gs_colored_contacts and not supports_colored_contacts:
            raise ValueError("Colored contacts require discontinuous grid strain, particle contacts, and GS or GS-SOA")
        self._collider_recovery_time = _recovery_time(config.collider_recovery_time, "collider_recovery_time")
        self._collider_contact_gap = (
            particle_contact_gap(self._mpm_model.voxel_size) if self.collider_basis.startswith("pic") else 0.0
        )

        if config.collider_velocity_mode not in ("forward", "backward"):
            raise ValueError(f"Invalid collider velocity mode: {config.collider_velocity_mode}")
        self.collider_velocity_mode = config.collider_velocity_mode

        warmstart_mode = config.warmstart_mode
        if warmstart_mode not in ("none", "auto", "particles", "grid", "smoothed"):
            raise ValueError(f"Invalid warmstart mode: {warmstart_mode}")
        if warmstart_mode == "auto":
            warmstart_mode = "particles" if self._sparse_rebuildable or self.strain_basis in ("P1d", "Q1d") else "grid"
        if self._sparse_rebuildable and warmstart_mode in ("grid", "smoothed"):
            raise ValueError(
                f"Config.warmstart_mode={config.warmstart_mode!r} is not supported with rebuildable sparse grids "
                "because their topology changes in place; use 'none', 'auto', or 'particles'."
            )
        self._stress_warmstart = "" if warmstart_mode == "none" else warmstart_mode

        self._use_cuda_graph = self.model.device.is_cuda and wp.is_conditional_graph_supported()

        self._timers_use_nvtx = False

        # Materialize graph-persistent topology and buffers before callers can capture step().
        self._last_step_data = LastStepData()
        # Proxy-body collider impulses since the last proxy sync, summed over sub-steps.
        self._proxy_body_impulse = None
        self._proxy_body_step_impulse = None
        self._proxy_collider_body_qd = None
        self._backward_collider_body_qd = None
        self._backward_collider_body_q_prev = None
        if model.body_count > 0 and np.any(model.body_flags.numpy() & int(newton.BodyFlags.PROXY)):
            self._proxy_body_impulse = wp.zeros(model.body_count, dtype=wp.spatial_vector, device=model.device)
            self._proxy_body_step_impulse = wp.zeros_like(self._proxy_body_impulse)
            self._proxy_collider_body_qd = wp.zeros_like(self._proxy_body_impulse)
            # Allocated in either mode, since collider_velocity_mode may change after construction.
            self._backward_collider_body_qd = wp.zeros_like(self._proxy_body_impulse)
            self._backward_collider_body_q_prev = wp.zeros(model.body_count, dtype=wp.transform, device=model.device)
        with wp.ScopedDevice(model.device):
            self._scratchpad = ImplicitMPMScratchpad()
            pic = self._particles_to_cells(model.particle_q)
            self._rebuild_scratchpad(pic)
            self._require_velocity_space_fields(self._scratchpad, self._mpm_model.enable_compliance)
            self._require_collision_space_fields(self._scratchpad, self._last_step_data)
            self._require_strain_space_fields(self._scratchpad, self._last_step_data)
            if self._sparse_rebuildable and self.collider_basis[:3] != "pic":
                # Allocated before any capture, so graphs do not record the initialization.
                self._last_step_data.require_keyed_impulses(self._scratchpad.collider_node_count, model.device)
            if self._mpm_model.enable_compliance:
                self._warm_elasticity_temporaries(pic)

        self._velocity_nodes_per_strain_sample = (
            self._scratchpad.velocity_nodes_per_element
            if self.strain_basis != "Q1" and self.velocity_basis == "Q1"
            else -1
        )

    def setup_collider(
        self,
        *,
        collider_meshes: list[wp.Mesh] | None = None,
        collider_body_ids: list[int] | None = None,
        collider_margins: list[float] | None = None,
        collider_friction: list[float] | None = None,
        collider_adhesion: list[float] | None = None,
        collider_projection_threshold: list[float] | None = None,
        collider_particle_ids: list[list[int] | wp.array[int] | None] | None = None,
        model: newton.Model | None = None,
        body_com: wp.array | None = None,
        body_mass: wp.array | None = None,
        body_inv_inertia: wp.array | None = None,
        body_q: wp.array | None = None,
        collider_world_ids: list[int] | None = None,
        collider_material_counts: list[int | None] | None = None,
    ) -> None:
        """Configure collider geometry and material properties.

        By default, collisions are set up against all shapes in the model with
        ``newton.ShapeFlags.COLLIDE_PARTICLES``. Use this method to customize
        collider sources, materials, or to read colliders from a different model. Per-shape MPM material
        attributes are read during setup; call this method again to apply later changes.

        Convex-hull shapes (:attr:`newton.GeoType.CONVEX_MESH`) collide by the convex
        hull of their vertices. Building that hull requires ``scipy``, which the
        ``newton[importers]`` extra installs.

        Args:
            collider_meshes: Warp triangular meshes used as colliders.
            collider_body_ids: For dynamic colliders, per-mesh body ids.
            collider_margins: Per-mesh signed distance offsets (m).
            collider_friction: Per-mesh Coulomb friction coefficients. They replace the shapes' values,
                also for shapes whose friction mode is :attr:`~newton.ShapeFrictionMode.NONE`.
            collider_adhesion: Per-mesh adhesion (Pa).
            collider_projection_threshold: Per-mesh projection threshold (m).
            collider_particle_ids: For deformable mesh colliders, model particle ids corresponding to each mesh vertex.
            collider_material_counts: Number of materials to allocate per collider (default 1), to be assigned
                per face with :meth:`collider_face_materials`. Body colliders allocate
                ``max(shape count, count)`` materials, the first ones being the shape materials.
            model: The model to read collider properties from. Default to solver's model.
            body_com: For dynamic colliders, per-body center of mass.
            body_mass: For dynamic colliders, per-body effective mass. When omitted, bodies flagged
                with :attr:`newton.BodyFlags.KINEMATIC` have zero effective mass. An explicit array
                is authoritative.
            body_inv_inertia: For dynamic colliders, per-body inverse inertia.
            body_q: For dynamic colliders, per-body initial transform.
            collider_world_ids: Per-collider Newton world IDs. Custom meshes default to global
                (``-1``). In isolated mode, body-backed colliders infer their body's world and
                require any supplied ID to match. Shared-mode default discovery globalizes
                colliders. IDs must be ``-1`` or in ``[0, model.world_count)``.

                .. experimental::

                    Per-world MPM collider filtering may change without prior notice.

        Raises:
            ValueError: If collider-aligned inputs have different lengths, a world ID is invalid,
                an isolated external collider model has a different ``world_count``, or an isolated
                global body-backed collider is dynamic. Replicate a global dynamic collider per
                world, make it static or kinematic, or disable ``Config.separate_worlds``.
        """
        if self._particle_activity is not None:
            self._particle_activity.restore()
        self._mpm_model.setup_collider(
            collider_meshes=collider_meshes,
            collider_body_ids=collider_body_ids,
            collider_thicknesses=collider_margins,
            collider_friction=collider_friction,
            collider_adhesion=collider_adhesion,
            collider_projection_threshold=collider_projection_threshold,
            collider_particle_ids=collider_particle_ids,
            model=model,
            body_com=body_com,
            body_mass=body_mass,
            body_inv_inertia=body_inv_inertia,
            body_q=body_q,
            collider_world_ids=collider_world_ids,
            collider_material_counts=collider_material_counts,
        )

        self._last_step_data.save_collider_current_position(self._mpm_model.collider_body_q)
        if self._particle_activity is not None:
            self._particle_activity.refresh(self._mpm_model)

    def collider_face_materials(self, collider_id: int) -> wp.array[int]:
        """Return a writable view of the per-face material ids of a collider.

        Entries are collider-local material indices, i.e. ``k`` selects the material at index ``k`` of the views
        returned by :meth:`collider_materials`. Values outside ``[0, count)`` are clamped to that range. Writing to
        the view takes effect on the next step and is safe inside captured graphs. Face order follows the collider
        mesh; for body colliders, faces of successive shapes are concatenated.

        Args:
            collider_id: Collider index, in the order the colliders were discovered or passed to
                :meth:`setup_collider`.

        Returns:
            View into the solver's face material table. It is invalidated by the next :meth:`setup_collider` call.
        """
        offset, count = self._mpm_model.collider_face_ranges[collider_id]
        return self._mpm_model.collider.face_material_index[offset : offset + count]

    def collider_materials(self, collider_id: int) -> dict[str, wp.array[float]]:
        """Return writable views of the material values of a collider.

        The views are indexed by the collider-local material index ``k``, as in :meth:`collider_face_materials`.
        Body colliders own one material per collision shape, in shape order, followed by any extra materials
        requested through ``collider_material_counts``. Mesh colliders own ``collider_material_counts[collider_id]``
        materials (1 by default).

        Args:
            collider_id: Collider index, see :meth:`collider_face_materials`.

        Returns:
            Dictionary with keys ``"friction"`` (Coulomb coefficient), ``"adhesion"`` [Pa],
            ``"projection_threshold"`` [m] and ``"margin"`` [m].
            The views are invalidated by the next :meth:`setup_collider` call.

        Warning:
            The collider's query range is derived at setup from the largest margin among its materials.
            Setting a margin above that construction-time maximum can lead to unexpected failures,
            such as missed contacts; call :meth:`setup_collider` again with larger ``collider_margins`` instead.

            The contact face is selected by geometric distance, so margins that differ between nearby
            faces apply to the nearest face only; a face with a larger margin can be missed when a
            closer face has a smaller one.
        """
        first, count = self._mpm_model.collider_material_ranges[collider_id]
        collider = self._mpm_model.collider
        return {
            "friction": collider.material_friction[first : first + count],
            "adhesion": collider.material_adhesion[first : first + count],
            "projection_threshold": collider.material_projection_threshold[first : first + count],
            "margin": collider.material_thickness[first : first + count],
        }

    @property
    def voxel_size(self) -> float:
        """Grid voxel size used by the solver."""
        return self._mpm_model.voxel_size

    @property
    def step_status(self) -> wp.array[wp.uint32] | None:
        """Persistent device validity for guarded CUDA standard-PIC grid layouts.

        Zero means no capacity failure; nonzero is sticky until reset. On a
        fault the in-place particle state freezes before failed grid indexing
        or physics, rather than advancing a clipped working set. Consume on
        the GPU, or call check_sparse_grid_rebuild_status at a diagnostic or
        final validation boundary. None means legacy host checks are required.

        .. experimental::

            Resolve this solver-owned view again after changing capacities.
        """
        return self._step_status if self._device_guarded else None

    @property
    def particle_activity(self) -> wp.array[wp.int32] | None:
        """Per-particle sleep state: 0 sleeping, 1 support boundary, 2 awake.

        Return ``None`` when automatic sleeping is disabled. The array is
        solver-owned and updated by :meth:`step`; do not modify it.

        .. experimental::

            Particle sleeping and its diagnostic representation may change.
        """
        return None if self._particle_activity is None else self._particle_activity.activity

    def set_particle_sleeping(
        self,
        *,
        enabled: bool = True,
        patch_size: float | None = None,
        velocity_threshold: float = 0.01,
        strain_threshold: float | None = None,
        stress_threshold: float = 0.05,
        stress_filter_time: float = 0.0,
        stress_min_strain_rate: float = 0.02,
        sleep_time: float = 0.5,
        collider_margin: float | None = None,
        collider_lookahead: float = 0.1,
        planning_interval: int = 1,
        min_moving_particles: int = 1,
        spill_velocity_threshold: float = 0.3,
    ) -> None:
        """Enable or disable automatic sleeping of settled particle patches.

        Sleeping patches are excluded from the sparse simulation grid. Moving
        particles, applied forces, and approaching colliders wake nearby
        patches along their predicted travel. Stress changes keep their own
        patch awake without propagating wake requests. A surrounding layer of
        stationary kinematic particles supports the awake material. Sleeping and support particles
        retain their constitutive history and stored velocities for reactivation.
        Caller-owned particle flags and masses are preserved.

        This runtime optimization is disabled by default and has no USD
        authoring representation. Set ``Config.reuse_grid_topology=True`` to
        enable its guarded device runtime before capture; changing runtime
        configuration requires recapturing graphs. CUDA standard PIC with a
        bounded sparse grid and no gradients is required. Choose thresholds
        for the material: low-speed creep can be frozen, and velocity and
        stress criteria do not establish equilibrium.

        Args:
            enabled: Enable sleeping, or restore all eligible particles when false.
            patch_size: Activity patch edge length [m]. Defaults to two voxels;
                must be at least two voxels. The stationary support halo expands
                to cover the velocity basis's shared-node stencil.
            velocity_threshold: Maximum quiet particle speed [m/s].
            strain_threshold: Maximum quiet velocity-gradient Frobenius norm [1/s].
                Defaults to ``velocity_threshold / voxel_size``, bounding
                affine velocity variation over one voxel by the speed threshold.
            stress_threshold: Maximum relative quiet stress change per step.
                Pressure and deviatoric stress use independent scales, each
                with a 100 Pa floor.
            stress_filter_time: Signed stress exponential averaging time [s].
                Zero disables filtering. Filtering can suppress contact chatter
                but delay waking under gradually changing loads.
            stress_min_strain_rate: Minimum symmetric velocity-gradient norm
                for filtered stress changes to wake a patch [1/s]. Does not
                suppress velocity, affine motion, force, or non-finite wake requests.
            sleep_time: Continuous quiet time before a patch can sleep [s].
            collider_margin: Additional collider wake distance [m]. Defaults
                to two voxels. Unmoving colliders allow material to sleep.
            collider_lookahead: Collider and particle motion prediction interval [s].
                Collider sweeps always cover at least the current substep.
                Particle sweeps also include two voxels of forward support.
            planning_interval: Number of substeps between full motion and stress
                planning passes. Applied forces, fast particles, non-finite
                velocities, prescribed motion, and moving colliders are checked
                every substep. Dynamic-particle affine motion and stress,
                including non-finite values, are evaluated on planning passes.
            min_moving_particles: Ordinary translating particles required to
                keep an activity patch awake. Prescribed and affine motion,
                stress changes, and urgent requests bypass this count.
            spill_velocity_threshold: Speed above which particles bypass count
                gating and request a swept wake every substep [m/s].

        Raises:
            ValueError: If the grid or device is unsupported, a distance or
                threshold is invalid, or configuration occurs during capture.

        .. experimental::

            Automatic particle sleeping, its thresholds, and support behavior
            may change without prior notice.
        """
        if self.model.device.is_capturing:
            raise ValueError("Configure particle sleeping before CUDA graph capture.")
        if not enabled:
            if self._particle_activity is not None:
                self._particle_activity.restore()
                self._particle_activity = None
            return
        if not self._device_guarded:
            raise ValueError(
                "Particle sleeping requires Config.reuse_grid_topology=True, CUDA standard PIC, "
                "a bounded sparse grid, and no gradients."
            )

        patch_size = 2.0 * self.voxel_size if patch_size is None else float(patch_size)
        collider_margin = 2.0 * self.voxel_size if collider_margin is None else float(collider_margin)
        strain_threshold = (
            float(velocity_threshold) / self.voxel_size if strain_threshold is None else float(strain_threshold)
        )
        parameters = {
            "patch_size": patch_size,
            "velocity_threshold": velocity_threshold,
            "strain_threshold": strain_threshold,
            "stress_threshold": stress_threshold,
            "stress_filter_time": stress_filter_time,
            "stress_min_strain_rate": stress_min_strain_rate,
            "sleep_time": sleep_time,
            "collider_margin": collider_margin,
            "collider_lookahead": collider_lookahead,
            "spill_velocity_threshold": spill_velocity_threshold,
        }
        parameters = {name: float(value) for name, value in parameters.items()}
        for name, value in parameters.items():
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"Particle sleeping {name} must be finite and non-negative, got {value}.")
        if patch_size < 2.0 * self.voxel_size:
            raise ValueError("Particle sleeping patch_size must be at least two voxels.")
        for name, value in (("planning_interval", planning_interval), ("min_moving_particles", min_moving_particles)):
            if isinstance(value, (bool, np.bool_)):
                raise ValueError(f"Particle sleeping {name} must be a positive integer.")
            try:
                integer_value = operator.index(value)
            except TypeError as error:
                raise ValueError(f"Particle sleeping {name} must be a positive integer.") from error
            if not 0 < integer_value <= np.iinfo(np.int32).max:
                raise ValueError(f"Particle sleeping {name} must be a positive 32-bit integer.")
            parameters[name] = integer_value

        from .particle_activity import ParticleActivity  # noqa: PLC0415

        if self._particle_activity is not None:
            self._particle_activity.restore()
        basis_type, degree, discontinuous = _parse_grid_basis_name(self.velocity_basis)
        # Two particles can share a B-spline node across degree + 1 voxels.
        # Element-local bases share nodes only across adjacent cells.
        support_width = degree + 1 if basis_type == "B" and not discontinuous else 2
        self._particle_activity = ParticleActivity(
            self.model,
            self._mpm_model,
            voxel_size=self.voxel_size,
            support_radius=math.ceil(support_width * self.voxel_size / patch_size),
            **parameters,
        )

    @property
    def particle_working_set_capacity(self) -> int | None:
        """Maximum evaluated particles, or ``None`` when compact PIC is disabled.

        .. experimental::

            This capacity belongs to the experimental bounded particle
            working-set API in :meth:`set_particle_working_set`.
        """
        return None if self._particle_working_set is None else self._particle_working_set.indices.shape[0]

    @property
    def particle_working_set_required_count(self) -> wp.array | None:
        """Device scalar containing the latest required evaluation-slot count.

        Paged working sets include inactive lanes and final-page padding in
        this count. Read it outside the hot loop for capacity diagnostics;
        the backing particle count and constitutive state remain unchanged.

        .. experimental::

            This device count belongs to the experimental bounded particle
            working-set API in :meth:`set_particle_working_set`.
        """
        return None if self._particle_working_set is None else self._particle_working_set.count

    @property
    def particle_streaming(self) -> ParticleStreaming | CachedParticleStreaming | None:
        """Streaming particle pool configured by :meth:`set_particle_streaming`, or None.

        .. experimental::

            Runtime-only pool management. The interface may change.
        """
        return self._particle_streaming

    def set_particle_streaming(
        self,
        state: newton.State,
        *,
        body_indices: Sequence[int] | None,
        size: Sequence[float] = (1.0, 1.0),
        margin: float = 0.2,
        tile_size: float = 0.2,
        surface_mesh: wp.Mesh | Sequence[wp.Mesh] | None = None,
        surface_shapes: Sequence[int] | None = None,
        world_origins: Sequence[Sequence[float]] | np.ndarray | None = None,
        spawn_heights: Sequence[float] | np.ndarray | None = None,
        model: newton.Model | None = None,
        particle_cache: dict[str, Any] | None = None,
    ) -> ParticleStreaming | CachedParticleStreaming | None:
        """Configure an existing particle pool to follow anchor bodies.

        The model owns a fixed number of particles. As the window moves, material
        leaving the pool is recycled at the entering edge with fresh history, or,
        with ``cache``, saved and restored when the pool returns.
        The surrounding ring provides stationary support. Use the returned pool's
        ``update(state)`` before each step, ``post_step(state)`` after it, and
        ``check_status()`` before using the results of a rollout.

        Args:
            state: Current input state for particle history and anchor poses.
                For a coupled solver, the MPM entry's state.
            body_indices: Anchor body row per world. None disables streaming.
            size: XY size of the dynamic window [m].
            margin: Width of its stationary support ring [m].
            tile_size: Step by which the window moves [m]. Must not exceed margin.
            surface_mesh: Static surface used to place recycled particles, in world
                coordinates: one mesh for all worlds, or one mesh per world.
            surface_shapes: Alternative to ``surface_mesh``: indices of collision shapes
                that form the surface, for example a test bed in each world. Global
                shapes give one surface shared by all worlds; shapes that belong to
                worlds give each world the surface of its own shapes. Shapes on a body
                are placed at the body's pose in the model and do not follow it.
            world_origins: Positions of the initial pool centers [m].
            spawn_heights: Surface height used to author each initial pool [m].
                Not used with ``particle_cache``.
            model: Parent model of a coupled solver. The pool then writes the parent's
                particle arrays, ``body_indices`` index the parent's bodies, and
                ``update(state)`` takes the parent state. None for standalone MPM.
            particle_cache: None keeps a fixed pool whose recycled particles get the default
                material state. Otherwise the settings of a tile cache, which saves the
                tiles a pool leaves and restores them on return: ``depth`` of the
                particle layer [m], ``tile_template`` (positions [m] of one tile's
                particles, Z relative to the surface: negative for a layer below the
                surface, positive for a layer resting on it), ``tile_radius`` [m],
                ``max_cached_particles_per_world`` and ``max_visited_tiles_per_world``,
                ``settle_time_s`` [s], ``settle_speed`` [m/s] and ``settle_dt`` [s] of the
                one-time template settling run, and optionally ``world_bounds`` [m], one
                rectangle (x min, y min, x max, y max) per world that holds its pool, and
                ``cache_property``, the particle properties a saved tile keeps besides the
                positions: any of ``"particle_qd"``, ``"particle_qd_grad"``,
                ``"particle_elastic_strain"``, ``"particle_Jp"``, ``"particle_stress"`` and
                ``"particle_transform"``. Properties left out return in the default
                material state and take no memory in the store; None keeps all.
                The model must hold the spare particle slots, and ``body_indices`` may
                list several anchors per world as a ``(world_count, anchors)`` array
                whose rows are padded with -1 at their end.

        Returns:
            The :class:`~newton.solvers.ParticleStreaming` or
            :class:`~newton.solvers.CachedParticleStreaming` pool, or None when disabled.

        Raises:
            RuntimeError: Configuration attempted inside capture or while already configured.
            ValueError: Missing inputs, a coupled solver without its parent model, or a fixed grid.

        .. experimental::

            Streaming is an experimental runtime operation.
            Configure it between steps and recapture graphs after changing it.
        """
        if self.model.device.is_capturing:
            raise RuntimeError("Configure particle streaming outside CUDA graph capture.")
        if body_indices is None:
            if self._particle_streaming is not None:
                self._particle_streaming._restore_mass()
                self._particle_streaming = None
            return None
        if self._particle_streaming is not None:
            raise RuntimeError("Disable the existing particle streaming pool before configuring a new one.")
        if model is None and not isinstance(self.model, newton.Model):
            raise ValueError("Particle streaming in a coupled solver requires the parent model.")
        if self.grid_type == "fixed":
            raise ValueError("Particle streaming requires a non-fixed grid that can follow the moving pool.")
        if (surface_mesh is None) == (surface_shapes is None):
            raise ValueError("Provide either the streaming surface mesh or the shapes that form the surface.")
        if world_origins is None or (particle_cache is None and spawn_heights is None):
            raise ValueError("Provide the streaming world origins and spawn heights.")
        self._validate_reset_inputs(state)
        self.check_sparse_grid_rebuild_status()

        from .particle_streaming import (  # noqa: PLC0415
            CachedParticleStreaming,
            ParticleStreaming,
            surface_meshes_from_shapes,
        )

        if surface_shapes is not None:
            surface_mesh = surface_meshes_from_shapes(self.model if model is None else model, surface_shapes)

        if particle_cache is not None:
            self._particle_streaming = CachedParticleStreaming(
                self,
                state,
                body_indices=body_indices,
                patch_size=size,
                patch_margin=margin,
                tile_size=tile_size,
                surface_mesh=surface_mesh,
                world_origins=world_origins,
                model=model,
                **particle_cache,
            )
            return self._particle_streaming
        self._particle_streaming = ParticleStreaming(
            self,
            state,
            body_indices=body_indices,
            size=size,
            margin=margin,
            tile_size=tile_size,
            surface_mesh=surface_mesh,
            world_origins=world_origins,
            spawn_heights=spawn_heights,
            model=model,
        )
        return self._particle_streaming

    def set_particle_working_set(
        self,
        state: newton.State,
        *,
        particle_capacity: int,
        page_size: int = 0,
        max_active_cell_count: int | None = None,
        max_leaf_node_count: int | None = None,
    ) -> None:
        """Reserve a bounded PIC working set without changing particle resolution.

        Active particles, including stationary support particles, occupy a
        fixed-capacity quadrature pool. With ``page_size=0``, their original
        IDs are compacted when membership changes. Positive page sizes compact
        requested contiguous original-ID pages instead; page membership is
        cached while individual lane activity still refreshes every substep.
        Every particle keeps its original model index, material properties,
        and constitutive history on the device. Activity planning and state
        preservation still inspect the full particle backing arrays.

        Requires ``Config.reuse_grid_topology=True`` for guarded device stepping.
        Call after settling and activity classification, outside graph capture.
        Destroy existing captured graphs before calling and capture again after
        an uncaptured warm-up. Reconfiguration discards grid-backed warm starts
        while retaining particle history, activity timers, and collider poses.
        The current active population must fit; future overflow suppresses the
        entire particle update and is reported by
        :meth:`check_particle_working_set_status` or
        :meth:`check_sparse_grid_rebuild_status`. Check after graph replay before
        using the resulting state, then increase capacities and recapture.

        Args:
            state: Current particle state, used to rebuild the grid.
            particle_capacity: Maximum evaluation slots, including inactive
                page lanes. It must not exceed the model particle count rounded
                up to a complete page, and must be divisible by ``page_size``
                when paging is enabled.
            page_size: Number of original particle IDs per evaluation page;
                zero selects dense compaction. Paging retains full device
                backing state and does not provide out-of-core storage.
            max_active_cell_count: Optional replacement sparse cell capacity.
            max_leaf_node_count: Optional replacement sparse leaf-node capacity;
                ``-1`` selects automatic sizing.

        Raises:
            ValueError: If called during capture, capacities are invalid, the
                current active population exceeds capacity, or the solver is
                not using CUDA, standard PIC, and a rebuildable sparse grid.

        .. experimental::

            Bounded particle working sets and their capacity API may change
            without prior notice.
        """
        if self.model.device.is_capturing:
            raise ValueError("Configure the particle working set before CUDA graph capture.")
        if not self._device_guarded:
            raise ValueError(
                "Particle working sets require Config.reuse_grid_topology=True, CUDA standard PIC, "
                "a bounded sparse grid, and no gradients."
            )
        self._validate_reset_inputs(state)
        if isinstance(page_size, (bool, np.bool_)):
            raise ValueError("page_size must be a non-negative integer.")
        try:
            page_size = operator.index(page_size)
        except TypeError as error:
            raise ValueError("page_size must be a non-negative integer.") from error
        if not 0 <= page_size <= np.iinfo(np.int32).max:
            raise ValueError("page_size must be a non-negative 32-bit integer.")
        if isinstance(particle_capacity, (bool, np.bool_)):
            raise ValueError("particle_capacity must be a positive integer within the particle backing capacity.")
        try:
            capacity = operator.index(particle_capacity)
        except TypeError as error:
            raise ValueError("particle_capacity must be a positive integer.") from error
        maximum_capacity = self._initial_particle_count
        if page_size:
            maximum_capacity = ((maximum_capacity + page_size - 1) // page_size) * page_size
            if maximum_capacity > np.iinfo(np.int32).max:
                raise ValueError("Paged particle backing capacity exceeds the supported integer indexing range.")
            if capacity % page_size != 0:
                raise ValueError("particle_capacity must be divisible by page_size.")
        if not 0 < capacity <= min(maximum_capacity, np.iinfo(np.int32).max):
            raise ValueError("particle_capacity must be a positive integer within the particle backing capacity.")
        cell_capacity = self.max_active_cell_count
        if max_active_cell_count is not None:
            cell_capacity = _validate_sparse_grid_node_capacity("max_active_cell_count", max_active_cell_count)
            if cell_capacity < 1:
                raise ValueError("max_active_cell_count must be positive for a particle working set.")
        leaf_capacity = self.max_leaf_node_count
        if max_leaf_node_count is not None:
            leaf_capacity = _validate_sparse_grid_node_capacity("max_leaf_node_count", max_leaf_node_count)

        flags = self._mpm_model.particle_flags.numpy()
        positions = state.particle_q.numpy()
        active = ((flags & int(newton.ParticleFlags.ACTIVE)) != 0) & np.isfinite(positions).all(axis=1)
        required_count = (
            int(np.unique(np.flatnonzero(active) // page_size).size) * page_size
            if page_size
            else int(np.count_nonzero(active))
        )
        if required_count > capacity:
            raise ValueError(
                f"Particle working set requires {required_count} slots, but particle_capacity is {capacity}."
            )

        previous = {
            name: getattr(self, name, None)
            for name in (
                "_particle_working_set",
                "_scratchpad",
                "_last_step_data",
                "_grid_status",
                "_grid_accumulated_status",
                "_grid_point_mask",
                "max_active_cell_count",
                "max_leaf_node_count",
                "_topology_partition",
                "_topology_mask",
                "_topology_previous_mask",
                "_topology_mark_kernel",
                "_step_status",
                "_step_valid",
            )
        }
        with wp.ScopedDevice(self.model.device):
            try:
                self._particle_working_set = _ParticleWorkingSet(
                    self._initial_particle_count, capacity, self._separate_worlds, self.model.device, page_size
                )
                self.max_active_cell_count = cell_capacity
                self.max_leaf_node_count = leaf_capacity
                self._grid_status = None
                self._grid_accumulated_status = None
                self._grid_point_mask = None
                self._topology_partition = None
                self._topology_mask = None
                self._topology_previous_mask = None
                self._step_status = wp.zeros(1, dtype=wp.uint32, device=self.model.device)
                self._step_valid = wp.ones(1, dtype=int, device=self.model.device)
                self._topology_invalid.fill_(1)
                self._scratchpad = ImplicitMPMScratchpad()
                self._last_step_data = LastStepData()
                self._last_step_data.body_q_prev = previous["_last_step_data"].body_q_prev
                pic = self._particles_to_cells(state.particle_q)
                self._rebuild_scratchpad(pic)
                self._require_velocity_space_fields(self._scratchpad, self._mpm_model.enable_compliance)
                self._require_collision_space_fields(self._scratchpad, self._last_step_data)
                self._require_strain_space_fields(self._scratchpad, self._last_step_data)
                if self.collider_basis[:3] != "pic":
                    self._last_step_data.require_keyed_impulses(self._scratchpad.collider_node_count, self.model.device)
            except Exception:
                self.__dict__.update(previous)
                raise

    def check_particle_working_set_status(self) -> None:
        """Synchronize and raise on compact particle capacity overflow.

        Failures accumulate until :meth:`reset` or working-set reconfiguration.
        An overflowing step retains particle state rather than evaluating a
        clipped subset. Check outside capture before accepting a rollout;
        guarded layouts also expose :attr:`step_status` to GPU consumers.

        Raises:
            RuntimeError: If called during graph capture or a particle working
                set has exceeded its reserved capacity.

        .. experimental::

            This status check belongs to the experimental bounded particle
            working-set API in :meth:`set_particle_working_set`.
        """
        if self._particle_working_set is None:
            return
        if self.model.device.is_capturing:
            raise RuntimeError("Cannot inspect particle working set status during graph capture.")
        required = int(self._particle_working_set.overflow.numpy()[0])
        if required:
            raise RuntimeError(
                f"Implicit MPM particle working set requires {required} slots "
                f"(capacity {self.particle_working_set_capacity}). Increase particle_capacity and recapture."
            )

    def check_sparse_grid_rebuild_status(self) -> None:
        """Raise if a rebuildable sparse grid exceeded its reserved capacity.

        Rebuildable sparse-grid failures accumulate until a valid
        :meth:`reset`. Call this method outside graph capture after replay; the
        check synchronizes the solver device. Guarded layouts can defer this
        check to a validation boundary while consuming :attr:`step_status`
        on the GPU. Legacy layouts require checking after each replay.

        Raises:
            RuntimeError: If rebuild status is inspected during graph capture,
                or if a rebuild reported a capacity or topology failure.
        """
        self.check_particle_working_set_status()
        if self._grid_status is None:
            return
        if self.model.device.is_capturing:
            raise RuntimeError("Cannot inspect sparse grid rebuild status during graph capture")

        status = int(self._grid_status.numpy()[0])
        if self._grid_accumulated_status is not None:
            status |= int(self._grid_accumulated_status.numpy()[0])
        if status != wp.Volume.REBUILD_SUCCESS:
            raise _sparse_grid_rebuild_error(status)

    def _clear_sparse_grid_rebuild_status(self) -> None:
        """Clear sticky device faults at an explicit reset/reconfiguration boundary."""
        if self.model.device.is_capturing and not self._device_guarded:
            raise RuntimeError("Cannot clear sparse grid rebuild status during graph capture")
        if self._grid_status is not None:
            self._grid_status.zero_()
        if self._grid_accumulated_status is not None:
            self._grid_accumulated_status.zero_()
        if self._particle_working_set is not None:
            working_set = self._particle_working_set
            working_set.overflow.zero_()
            if working_set.page_size:
                working_set.page_mask.fill_(-1)
            else:
                working_set.mask.fill_(-1)
        self._step_status.zero_()
        self._step_valid.fill_(1)
        self._topology_invalid.fill_(1)

    @staticmethod
    def _validate_reset_array(
        array: wp.array | None,
        *,
        name: str,
        shape: tuple[int, ...],
        dtype,
        device: wp.Device,
    ) -> None:
        if not isinstance(array, wp.array):
            raise ValueError(f"state.{name} must be a Warp array.")
        if array.shape != shape:
            raise ValueError(f"state.{name} has shape {array.shape}, expected {shape}.")
        if array.dtype != dtype:
            raise TypeError(f"state.{name} has dtype {array.dtype}, expected {dtype}.")
        if array.device != device:
            raise ValueError(f"state.{name} is on device {array.device}, expected {device}.")

    def _validate_particle_count(self) -> None:
        """Raise if ``model.particle_count`` differs from the count at construction."""
        particle_count = int(self.model.particle_count)
        if particle_count != self._initial_particle_count:
            raise RuntimeError(
                "SolverImplicitMPM model.particle_count changed after construction: "
                f"expected {self._initial_particle_count}, got {particle_count}. "
                "Construct a new solver for a model with a different particle count."
            )

    def _validate_reset_inputs(self, state: newton.State) -> None:
        if state is None:
            raise ValueError("'state' argument is required.")

        self._validate_particle_count()
        world_count = int(self.model.world_count)
        if world_count != self._initial_world_count:
            raise RuntimeError(
                "SolverImplicitMPM model.world_count changed after construction: "
                f"expected {self._initial_world_count}, got {world_count}."
            )

        device = self.model.device
        particle_shape = (self._initial_particle_count,)
        self._validate_reset_array(
            state.particle_q,
            name="particle_q",
            shape=particle_shape,
            dtype=wp.vec3,
            device=device,
        )
        self._validate_reset_array(
            state.particle_qd,
            name="particle_qd",
            shape=particle_shape,
            dtype=wp.vec3,
            device=device,
        )
        if not hasattr(state, "mpm"):
            raise ValueError("state is missing the 'mpm' custom-attribute namespace.")
        for name, dtype in (
            ("particle_elastic_strain", wp.mat33),
            ("particle_transform", wp.mat33),
            ("particle_qd_grad", wp.mat33),
            ("particle_stress", wp.mat33),
            ("particle_Jp", wp.float32),
        ):
            self._validate_reset_array(
                getattr(state.mpm, name, None),
                name=f"mpm.{name}",
                shape=particle_shape,
                dtype=dtype,
                device=device,
            )

        if self.model.body_count > 0:
            self._validate_reset_array(
                state.body_q,
                name="body_q",
                shape=(self.model.body_count,),
                dtype=wp.transform,
                device=device,
            )

    def _reset_grid_warmstart_partition(self, name, field, scratch_field) -> fem.SpacePartition:
        scratch_partition = scratch_field.space_partition
        if field.space.topology == scratch_partition.space_topology:
            partition = scratch_partition
        else:
            partition = fem.make_space_partition(
                space_topology=field.space.topology,
                geometry_partition=scratch_partition.geo_partition,
                with_halo=False,
                max_node_count=field.dof_values.shape[0],
                environment_first=True,
                device=self.model.device,
                temporary_store=self.temporary_store,
            )

        environment_offsets = getattr(partition, "env_offsets", None)
        expected_shape = (self._initial_world_count + 1,)
        if environment_offsets is None or environment_offsets.shape != expected_shape:
            raise RuntimeError(
                f"Masked reset cannot selectively clear last-step {name}: its grid partition does not expose "
                f"environment offsets with shape {expected_shape}."
            )
        return partition

    def _validate_reset_warmstart_fields(
        self, world_mask: wp.array[wp.bool] | None
    ) -> tuple[fem.SpacePartition | None, fem.SpacePartition | None]:
        reset_partitions = []
        for name, field, scratch_field in (
            ("ws_impulse_field", self._last_step_data.ws_impulse_field, self._scratchpad.impulse_field),
            ("ws_stress_field", self._last_step_data.ws_stress_field, self._scratchpad.stress_field),
        ):
            if field is None:
                reset_partitions.append(None)
                continue

            expected_shape = (
                self._initial_particle_count
                if self._particle_working_set is not None and isinstance(field.space.basis, fem.PointBasisSpace)
                else field.space_partition.node_count(),
            )
            if field.dof_values.shape != expected_shape:
                raise ValueError(
                    f"last-step {name}.dof_values has shape {field.dof_values.shape}, expected {expected_shape}."
                )

            if world_mask is None or isinstance(field.space.basis, fem.PointBasisSpace):
                reset_partitions.append(None)
                continue
            if self._initial_world_count > 1 and not self._separate_worlds:
                raise RuntimeError(
                    "Masked reset cannot selectively clear grid-backed warm starts when "
                    "Config.separate_worlds=False for a multi-world model; set separate_worlds=True or reset all worlds."
                )
            reset_partitions.append(self._reset_grid_warmstart_partition(name, field, scratch_field))

        return tuple(reset_partitions)

    def _clear_reset_warmstarts(
        self,
        world_mask: wp.array[wp.bool] | None,
        reset_partitions: tuple[fem.SpacePartition | None, fem.SpacePartition | None],
    ) -> None:
        last_step_data = self._last_step_data
        if last_step_data.impulse_values is not None:
            if world_mask is None:
                last_step_data.impulse_keys.fill_(NODE_KEY_SENTINEL)
                last_step_data.impulse_values.zero_()
            else:
                wp.launch(
                    reset_values_by_lattice_key,
                    dim=last_step_data.impulse_values.shape[0],
                    inputs=[
                        world_mask,
                        self._initial_world_count,
                        last_step_data.impulse_keys,
                        last_step_data.impulse_values,
                    ],
                    device=self.model.device,
                )
        if self._last_step_data.gimp_stress is not None:
            valid = self._last_step_data.gimp_stress[1]
            if world_mask is None:
                valid.zero_()
            else:
                wp.launch(
                    reset_mpm_point_warmstart,
                    dim=self.model.particle_count,
                    inputs=[
                        self.model.particle_world,
                        world_mask,
                        self._initial_world_count,
                        valid.view(wp.types.vector(length=8, dtype=float)),
                    ],
                    device=self.model.device,
                )
        for field, partition in zip(
            (self._last_step_data.ws_impulse_field, self._last_step_data.ws_stress_field),
            reset_partitions,
            strict=True,
        ):
            if field is None:
                continue
            if world_mask is None:
                field.dof_values.zero_()
            elif self._initial_particle_count > 0 and isinstance(field.space.basis, fem.PointBasisSpace):
                point_values = field.dof_values
                wp.launch(
                    reset_mpm_point_warmstart,
                    dim=self._initial_particle_count,
                    inputs=[self.model.particle_world, world_mask, self._initial_world_count, point_values],
                    device=self.model.device,
                )
            elif partition is not None and partition.node_count() > 0:
                wp.launch(
                    reset_mpm_grid_warmstart,
                    dim=partition.node_count(),
                    inputs=[
                        world_mask,
                        self._initial_world_count,
                        partition.env_offsets,
                        partition.space_node_indices(),
                        field.dof_values,
                    ],
                    device=self.model.device,
                )

    @override
    def reset(
        self,
        state: newton.State,
        world_mask: wp.array[wp.bool] | None = None,
        flags: StateFlags | int | None = None,
    ) -> None:
        """Reset implicit MPM history for all or selected worlds.

        Particle history is reset when ``flags`` includes either
        :attr:`~newton.StateFlags.PARTICLE_Q` or
        :attr:`~newton.StateFlags.PARTICLE_QD`. If ``flags`` is ``None``, all
        particle history is reset. Particle- and grid-backed warm starts are
        cleared for selected worlds. Grid-backed warm starts cannot be
        selectively cleared on a shared multi-world grid; use
        :attr:`Config.separate_worlds` or a full reset. A full reset clears
        every warm-start field. Sparse-grid rebuild status is always cleared at
        a valid reset boundary, and the previous-collider-pose cache is
        refreshed from ``state``. When present, the final mask entry selects
        global particle-backed history and collider poses whose world index is
        ``-1``.

        Args:
            state: Simulation state whose MPM history is modified in place.
            world_mask: Optional one-dimensional Warp boolean mask on the
                model device with shape ``(model.world_count + 1,)``. The final
                entry selects global objects whose world index is ``-1``. If
                ``None``, reset all worlds and global objects.

                .. experimental::

                    Selective per-world MPM reset behavior may change without prior notice.
            flags: Optional state bitmask. If ``None``, reset all particle
                history.
        """
        self._validate_reset_inputs(state)
        world_mask = self._normalize_reset_world_mask(world_mask)

        reset_partitions = self._validate_reset_warmstart_fields(world_mask)
        state_flags = int(StateFlags.ALL if flags is None else flags)
        reset_particle_history = bool(state_flags & int(StateFlags.PARTICLE))

        # Clearing first ensures a capture-time rejection cannot leave state
        # partially reset.
        if world_mask is None:
            self._clear_sparse_grid_rebuild_status()
        elif self._grid_status is not None:
            working_membership = None
            if self._particle_working_set is not None:
                working_set = self._particle_working_set
                working_membership = working_set.page_mask if working_set.page_size else working_set.mask
            wp.launch(
                _clear_sparse_grid_rebuild_status_masked,
                dim=1,
                inputs=[
                    world_mask,
                    self._grid_status,
                    self._grid_accumulated_status,
                    None if self._particle_working_set is None else self._particle_working_set.overflow,
                    working_membership,
                    self._step_status,
                    self._step_valid,
                    self._topology_invalid,
                ],
                device=self.model.device,
            )

        with wp.ScopedDevice(self.model.device):
            self._clear_reset_warmstarts(world_mask, reset_partitions)

            if reset_particle_history and self.model.particle_count > 0:
                if world_mask is None:
                    identity = wp.mat33(np.eye(3))
                    state.mpm.particle_elastic_strain.fill_(identity)
                    state.mpm.particle_transform.fill_(identity)
                    state.mpm.particle_qd_grad.zero_()
                    state.mpm.particle_stress.zero_()
                    state.mpm.particle_Jp.assign(self.model.mpm.particle_Jp)
                else:
                    wp.launch(
                        reset_mpm_particle_history,
                        dim=self.model.particle_count,
                        inputs=[
                            self.model.particle_world,
                            world_mask,
                            self._initial_world_count,
                            self.model.mpm.particle_Jp,
                            state.mpm.particle_elastic_strain,
                            state.mpm.particle_transform,
                            state.mpm.particle_qd_grad,
                            state.mpm.particle_stress,
                            state.mpm.particle_Jp,
                        ],
                        device=self.model.device,
                    )

            self._last_step_data.save_collider_current_position(
                state.body_q,
                body_world=self.model.body_world,
                world_mask=world_mask,
                world_count=self._initial_world_count,
            )
            self._last_step_data.gimp_warmstart_state = state
            if self._particle_activity is not None:
                self._particle_activity.reset(state, world_mask)

    @override
    def step(
        self,
        state_in: newton.State,
        state_out: newton.State,
        control: newton.Control,
        contacts: newton.Contacts,
        dt: float,
        *,
        observables: SolverBase.Observables | None = None,
    ) -> None:
        """Advance the simulation by one time step.

        Transfers particle data to the grid, solves the implicit rheology
        system, and transfers the result back to update particle positions,
        velocities, and stress.

        Args:
            state_in: Input state at the start of the step. If
                ``state_in.particle_f`` is allocated, it is applied as an
                external force [N] on each active, dynamic particle, in
                addition to gravity.
            state_out: Output state written with updated particle data.
                May be the same object as ``state_in`` for in-place stepping.
            control: Control input (unused; material parameters come from the model).
            contacts: Contact information (unused; collisions are handled internally).
            dt: Time step duration [s].
            observables: Optional solver observable arrays allocated by :meth:`observables`.
                This solver declares no supported observables, so only an empty
                container is accepted.
        """
        self.validate_observables(observables, contacts)
        self._require_unreduced_contacts(contacts)
        model = self.model

        with wp.ScopedDevice(model.device):
            if self._device_guarded and state_out is not state_in:
                wp.copy(state_out.particle_q, state_in.particle_q)
                wp.copy(state_out.particle_qd, state_in.particle_qd)
                for name in (
                    "particle_elastic_strain",
                    "particle_transform",
                    "particle_qd_grad",
                    "particle_stress",
                    "particle_Jp",
                ):
                    wp.copy(getattr(state_out.mpm, name), getattr(state_in.mpm, name))
            self._run_if_valid(lambda: self._advance_guarded(state_in, state_out, dt))

    def _run_if_valid(self, operation, on_invalid=None):
        """Keep eager and captured capacity guards consistent across particle-state consumers."""
        if self._device_guarded:
            wp.capture_if(self._step_valid, operation, on_invalid)
        else:
            operation()

    def _advance_guarded(self, state_in, state_out, dt):
        last_step_data = self._last_step_data
        if self._particle_activity is not None:
            if not math.isfinite(dt) or dt <= 0.0:
                raise ValueError("Particle sleeping requires a finite positive timestep.")
            with self._timer("Particle activity"):
                self._particle_activity.update(
                    state_in,
                    dt,
                    self._mpm_model.collider,
                    last_step_data.body_q_prev,
                    self._separate_worlds,
                    collider_velocity_mode=self.collider_velocity_mode,
                )
        # Overlap history belongs to the state it was produced for, or the
        # last reset state; fresh history is already invalid.
        if (
            last_step_data.gimp_stress is not None
            and last_step_data.gimp_warmstart_state is not None
            and last_step_data.gimp_warmstart_state is not state_in
        ):
            last_step_data.gimp_stress[1].zero_()
        grid_data = self._prepare_particle_grid(state_in.particle_q)

        def solve():
            pic = self._bin_particles(state_in.particle_q, *grid_data)
            collider_body_qd = self._proxy_collider_body_velocities(state_in, dt)
            if self.collider_basis[:3] == "pic" and self.collider_basis[3:].isdigit():
                contact_pic = self._scratchpad.contact_pic if self.gimp else pic
                if contact_pic is not None:
                    motion = PicContactMotion()
                    motion.flags = self._mpm_model.particle_flags
                    motion.positions = state_in.particle_q
                    motion.velocities = state_in.particle_qd
                    motion.radii = self._mpm_model.particle_radius
                    motion.world = self.model.particle_world
                    motion.gravity = self.model.gravity
                    motion.forces = state_in.particle_f
                    motion.inv_mass = self.model.particle_inv_mass
                    prioritize_pic_contacts(
                        contact_pic,
                        int(self.collider_basis[3:]),
                        self._particle_environment,
                        motion,
                        self._mpm_model.collider,
                        state_in.body_q,
                        collider_body_qd,
                        dt,
                        self._mpm_model.voxel_size,
                        self.temporary_store,
                    )
            scratch = self._rebuild_scratchpad(pic)
            self._step_impl(state_in, state_out, dt, pic, scratch, collider_body_qd)
            self._apply_proxy_body_impulses(state_in, state_out, collider_body_qd)
            scratch.release_temporaries()
            if last_step_data.gimp_stress is not None:
                last_step_data.gimp_warmstart_state = state_out

        self._run_if_valid(solve)

    @override
    def notify_model_changed(self, flags: ModelFlags | int) -> None:
        """Refresh solver data derived from the model.

        ``ModelFlags.PARTICLE_PROPERTIES`` refreshes everything derived from
        the particle flags, masses, radii and ``model.mpm.*`` material arrays:
        particle volumes and densities, and the transfer and material particle
        masks. This only launches kernels on existing arrays, so the
        notification may be issued every step and recorded in a CUDA graph.

        ``ModelFlags.MODEL_PROPERTIES`` triggers the same refresh, for
        compatibility with code that notified material changes this way. The
        particle and ``mpm:*`` attributes declare ``PARTICLE_PROPERTIES``
        (see :meth:`Model.get_attribute_notify_flags() <newton.Model.get_attribute_notify_flags>`),
        so wrappers that refresh attributes by flag, such as
        :class:`~newton.solvers.experimental.coupled.SolverCoupled`, refresh them for that flag only.

        Particle-property notifications restart the quiet timers when particle
        sleeping is enabled. The arrays captured by existing steps stay valid.

        The solver's code paths do not depend on the material values, so a CUDA
        graph that captured :meth:`step` follows any material change. With
        :attr:`Config.enable_compliance` set to ``False``, the elasticity
        system stays disabled and the elastic material parameters are ignored.

        Raises:
            RuntimeError: If either flag is set and ``model.particle_count``
                differs from the count at construction. The solver keeps
                per-particle state sized at construction, so a new particle
                count requires a new solver.
        """
        if flags & (ModelFlags.MODEL_PROPERTIES | ModelFlags.PARTICLE_PROPERTIES):
            self._validate_particle_count()
            self._mpm_model.notify_particle_material_changed()
            if self._particle_activity is not None:
                self._particle_activity.refresh_particles()

    @override
    def _non_graphable_model_flags(self) -> int:
        # Particle data is refreshed by kernels writing existing arrays, for both flags.
        return 0

    @override
    def coupling_eval_gravity_acceleration(
        self,
        out_body_acceleration: wp.array[wp.vec3] | None,
        out_particle_acceleration: wp.array[wp.vec3] | None,
    ) -> None:
        """Evaluate gravity acceleration applied internally by the MPM solver.

        Bodies get gravity only if they are proxies with a finite collider mass, which the solver integrates.
        """
        if out_body_acceleration is not None and out_body_acceleration.shape[0] > 0:
            wp.launch(
                _eval_mpm_proxy_body_gravity_kernel,
                dim=out_body_acceleration.shape[0],
                inputs=[
                    int(newton.BodyFlags.PROXY),
                    self.model.body_flags,
                    self._mpm_model.collider_body_mass,
                    self.model.gravity,
                    self.model.body_world,
                    out_body_acceleration,
                ],
                device=self.model.device,
            )
        if out_particle_acceleration is not None:
            super().coupling_eval_gravity_acceleration(None, out_particle_acceleration)

    def coupling_notify_input_state_update(
        self,
        state: newton.State,
        flags: StateFlags | int,
        *,
        iteration_restart: bool = False,
        dt: float = 0.0,
    ) -> None:
        """Synchronize deformable collider meshes after particle input-state updates.

        A proxy body pose or velocity sync, or an iteration restart, drops the accumulated proxy-body impulses.
        """
        del dt
        flags = int(flags)
        if self._proxy_body_impulse is not None and (
            iteration_restart or flags & int(StateFlags.BODY_Q | StateFlags.BODY_QD)
        ):
            self._proxy_body_impulse.zero_()
        update_points = bool(flags & StateFlags.PARTICLE_Q)
        update_velocities = bool(flags & StateFlags.PARTICLE_QD)
        if not (update_points or update_velocities) or not self._mpm_model.deformable_collider_vertex_ranges:
            return

        sync_points = update_points and state.particle_q is not None
        sync_velocities = update_velocities and state.particle_qd is not None
        if not (sync_points or sync_velocities):
            return

        # On iteration restart the source state is the same as at the start of
        # the outer step, so the collider mesh and its BVH are still valid from
        # the first call this step — skip the resync and refit.
        if iteration_restart:
            return

        for collider_id, vertex_start, vertex_end in self._mpm_model.deformable_collider_vertex_ranges:
            vertex_count = vertex_end - vertex_start
            if vertex_count <= 0:
                continue

            mesh = self._mpm_model._collider_meshes[collider_id]
            if sync_points:
                wp.launch(
                    _sync_mpm_proxy_particle_points_kernel,
                    dim=vertex_count,
                    inputs=[
                        vertex_start,
                        state.particle_q,
                        self._mpm_model.collider.collider_particle_ids,
                        mesh.points,
                    ],
                    device=self.model.device,
                )
                mesh.refit()
            if sync_velocities:
                wp.launch(
                    _sync_mpm_proxy_particle_velocities_kernel,
                    dim=vertex_count,
                    inputs=[
                        vertex_start,
                        state.particle_qd,
                        self._mpm_model.collider.collider_particle_ids,
                        mesh.velocities,
                    ],
                    device=self.model.device,
                )

    def coupling_rewind_proxy_body(
        self,
        body_local_to_proxy_global: wp.array[int],
        state: newton.State,
        coupling_forces: wp.array[wp.spatial_vector],
        body_gravity_acceleration: wp.array[wp.vec3],
        dt: float,
    ) -> None:
        """Remove lagged proxy wrenches and gravity from the velocities of compliant proxy colliders.

        The solver adds gravity back over its steps; see :meth:`coupling_eval_gravity_acceleration`.
        Gravity is evaluated from the current collider masses, as in the steps, rather than from the cached
        ``body_gravity_acceleration``.
        """
        del body_gravity_acceleration
        if state.body_q is None or state.body_qd is None or body_local_to_proxy_global.shape[0] == 0:
            return

        wp.launch(
            _rewind_mpm_proxy_bodies_kernel,
            dim=body_local_to_proxy_global.shape[0],
            inputs=[
                float(dt),
                body_local_to_proxy_global,
                coupling_forces,
                int(newton.BodyFlags.PROXY),
                self.model.body_flags,
                self.model.gravity,
                self.model.body_world,
                self._mpm_model.collider_body_mass,
                state.body_q,
                self.model.body_inv_inertia,
                self.model.body_inv_mass,
                state.body_qd,
            ],
            device=self.model.device,
        )

    def coupling_harvest_proxy_wrenches(
        self,
        body_local_to_proxy_global: wp.array[int],
        out_body_f: wp.array[wp.spatial_vector],
        *,
        body_qd_before: wp.array[wp.spatial_vector],
        state: newton.State,
        state_out: newton.State,
        contacts: newton.Contacts | None,
        dt: float,
    ) -> None:
        """Convert the collider impulses on proxy bodies to proxy-body wrenches.

        Returns the impulses of all steps since the last proxy sync divided by ``dt``, and consumes them.
        """
        del body_qd_before, state_out, contacts
        if dt <= 0.0:
            raise ValueError("MPM proxy wrench harvesting requires a positive dt")
        out_body_f.zero_()
        if self._proxy_body_impulse is None or state.body_q is None:
            return

        def harvest():
            wp.launch(
                _harvest_mpm_proxy_wrenches_kernel,
                dim=min(body_local_to_proxy_global.shape[0], self._proxy_body_impulse.shape[0]),
                inputs=[
                    float(dt),
                    body_local_to_proxy_global,
                    int(newton.BodyFlags.PROXY),
                    self.model.body_flags,
                    self._mpm_model.collider.body_com,
                    self.model.body_com,
                    state.body_q,
                    self._proxy_body_impulse,
                    out_body_f,
                ],
                device=self.model.device,
            )

        self._run_if_valid(harvest)

    def _proxy_collider_body_velocities(self, state_in: newton.State, dt: float) -> wp.array[wp.spatial_vector] | None:
        """Return the collider body velocities for one step, adding gravity to the integrated proxies."""
        if self._proxy_collider_body_qd is None or state_in.body_qd is None:
            return state_in.body_qd
        wp.launch(
            _apply_mpm_proxy_body_gravity_kernel,
            dim=self._proxy_collider_body_qd.shape[0],
            inputs=[
                float(dt),
                int(newton.BodyFlags.PROXY),
                self.model.body_flags,
                self._mpm_model.collider_body_mass,
                self.model.gravity,
                self.model.body_world,
                state_in.body_qd,
                self._proxy_collider_body_qd,
            ],
            device=self.model.device,
        )
        return self._proxy_collider_body_qd

    def _collider_body_motion(
        self,
        state_in: newton.State,
        last_step_data: LastStepData,
        collider_body_qd: wp.array[wp.spatial_vector] | None,
    ) -> tuple[wp.array[wp.spatial_vector] | None, wp.array[wp.transform] | None]:
        """Return the body velocities and previous poses the collider rasterization differentiates.

        In backward mode, integrated proxies keep their pose across sub-steps, so they use their velocity instead.
        """
        if self.collider_velocity_mode == "forward":
            return collider_body_qd, None
        if self._backward_collider_body_qd is None or collider_body_qd is None or state_in.body_q is None:
            return None, last_step_data.body_q_prev
        wp.launch(
            _select_mpm_backward_collider_motion_kernel,
            dim=self._backward_collider_body_qd.shape[0],
            inputs=[
                int(newton.BodyFlags.PROXY),
                self.model.body_flags,
                self._mpm_model.collider_body_mass,
                state_in.body_q,
                last_step_data.body_q_prev,
                collider_body_qd,
                self._backward_collider_body_qd,
                self._backward_collider_body_q_prev,
            ],
            device=self.model.device,
        )
        return self._backward_collider_body_qd, self._backward_collider_body_q_prev

    def _apply_proxy_body_impulses(
        self,
        state_in: newton.State,
        state_out: newton.State,
        collider_body_qd: wp.array[wp.spatial_vector] | None,
    ) -> None:
        """Accumulate this step's collider impulses on proxy bodies and write their velocity response.

        Without the response, every sub-step would resolve the same approach of the proxy again.
        """
        if self._proxy_body_impulse is None or state_in.body_q is None or collider_body_qd is None:
            return

        step_impulse = self._proxy_body_step_impulse
        step_impulse.zero_()
        wp.launch(
            _sum_mpm_proxy_body_impulses_kernel,
            dim=state_out.collider_ids.shape[0],
            inputs=[
                -(self._mpm_model.voxel_size**3),
                state_out.collider_ids,
                state_out.impulse_field.dof_values,
                state_out.collider_position_field.dof_values,
                self.collider_body_index,
                int(newton.BodyFlags.PROXY),
                self.model.body_flags,
                self._mpm_model.collider.body_com,
                state_in.body_q,
                step_impulse,
            ],
            device=self.model.device,
        )
        wp.launch(
            _apply_mpm_proxy_body_impulses_kernel,
            dim=step_impulse.shape[0],
            inputs=[
                step_impulse,
                int(newton.BodyFlags.PROXY),
                self.model.body_flags,
                self._mpm_model.collider_body_mass,
                self._mpm_model.collider_body_inv_inertia,
                state_in.body_q,
                collider_body_qd,
                self._proxy_body_impulse,
                state_out.body_qd,
            ],
            device=self.model.device,
        )

    def coupling_rewind_proxy_particle(
        self,
        particle_local_to_proxy_global: wp.array[int],
        state: newton.State,
        coupling_forces: wp.array[wp.vec3],
        particle_gravity_acceleration: wp.array[wp.vec3],
        dt: float,
    ) -> None:
        """Remove lagged velocity-level proxy forces from proxy particle velocities."""
        if state.particle_qd is None or particle_local_to_proxy_global.shape[0] == 0:
            return

        wp.launch(
            _rewind_mpm_proxy_particles_kernel,
            dim=particle_local_to_proxy_global.shape[0],
            inputs=[
                float(dt),
                particle_local_to_proxy_global,
                int(newton.ParticleFlags.PROXY),
                int(newton.ParticleFlags.ACTIVE),
                self.model.particle_flags,
                self._mpm_model.particle_flags,
                particle_gravity_acceleration,
                state.particle_f,
                coupling_forces,
                self.model.particle_inv_mass,
                state.particle_qd,
            ],
            device=self.model.device,
        )
        if (
            not hasattr(self, "_proxy_particle_qd_before")
            or self._proxy_particle_qd_before.shape != state.particle_qd.shape
        ):
            self._proxy_particle_qd_before = wp.empty_like(state.particle_qd)
        wp.copy(self._proxy_particle_qd_before, state.particle_qd)

    def coupling_harvest_proxy_particle_forces(
        self,
        particle_local_to_proxy_global: wp.array[int],
        out_particle_f: wp.array[wp.vec3],
        *,
        particle_qd_before: wp.array[wp.vec3],
        state: newton.State,
        state_out: newton.State,
        contacts: newton.Contacts | None,
        dt: float,
    ) -> None:
        """Convert MPM proxy momentum changes and collider impulses to forces."""
        if dt <= 0.0:
            raise ValueError("MPM proxy particle-force harvesting requires a positive dt")
        if particle_local_to_proxy_global.shape[0] == 0:
            return

        parent_harvest = super().coupling_harvest_proxy_particle_forces

        def harvest():
            parent_harvest(
                particle_local_to_proxy_global,
                out_particle_f,
                particle_qd_before=particle_qd_before,
                state=state,
                state_out=state_out,
                contacts=contacts,
                dt=dt,
            )
            if not self._mpm_model.deformable_collider_vertex_ranges:
                return

            wp.launch(
                _clear_inactive_mpm_proxy_particle_forces_kernel,
                dim=particle_local_to_proxy_global.shape[0],
                inputs=[
                    particle_local_to_proxy_global,
                    self._mpm_model.particle_flags,
                    int(newton.ParticleFlags.PROXY),
                    int(newton.ParticleFlags.ACTIVE),
                    out_particle_f,
                ],
                device=self.model.device,
            )
            impulses, positions, collider_ids = self.collect_collider_impulses(state)
            if collider_ids.shape[0] == 0:
                return

            wp.launch(
                _harvest_mpm_proxy_particle_forces_kernel,
                dim=collider_ids.shape[0],
                inputs=[
                    float(dt),
                    collider_ids,
                    impulses,
                    positions,
                    self._mpm_model.collider,
                    particle_local_to_proxy_global,
                    int(newton.ParticleFlags.PROXY),
                    self._mpm_model.particle_flags,
                    out_particle_f,
                ],
                device=self.model.device,
            )

        self._run_if_valid(harvest, out_particle_f.zero_)

    def collect_collider_impulses(self, state: newton.State | None) -> tuple[wp.array, wp.array, wp.array]:
        """Collect current collider impulses and their application positions.

        Returns a tuple of 3 arrays:
            - Impulse values in world units.
            - Collider positions in world units.
            - Collider id, that can be mapped back to the model's body ids using the ``collider_body_index`` property.
        """

        # Not stepped yet, read from preallocated scratchpad
        if not hasattr(state, "impulse_field"):
            state = self._scratchpad

        cell_volume = self._mpm_model.voxel_size**3
        return (
            -cell_volume * state.impulse_field.dof_values,
            state.collider_position_field.dof_values,
            state.collider_ids,
        )

    @property
    def collider_body_index(self) -> wp.array:
        """Array mapping collider indices to body indices.

        Returns:
            Per-collider body index array. Value is -1 for colliders that are not bodies.
        """
        return self._mpm_model.collider.collider_body_index

    def project_outside(self, state_in: newton.State, state_out: newton.State, dt: float, gap: float | None = None):
        """Project particles outside of colliders, and adjust their velocity and velocity gradients

        Args:
            state_in: The input state.
            state_out: The output state. Only particle_q, particle_qd, and particle_qd_grad are written.
            dt: The time step, for extrapolating the collider end-of-step positions from its current position and velocity.
            gap: Maximum distance for closest-point queries. With particle collider bases (``"pic"`` and
                ``"picN"``), it is measured from particle surfaces, so queries reach one particle radius further
                from particle centers. If None, the default is the voxel size times sqrt(3).
        """

        if self._device_guarded:
            if state_out is not state_in:
                wp.copy(state_out.particle_q, state_in.particle_q)
                wp.copy(state_out.particle_qd, state_in.particle_qd)
                wp.copy(state_out.mpm.particle_qd_grad, state_in.mpm.particle_qd_grad)
        self._run_if_valid(lambda: self._project_outside_valid(state_in, state_out, dt, gap))

    def _project_outside_valid(self, state_in, state_out, dt, gap):
        collider = self._mpm_model.collider
        prev_gap = collider.query_max_dist
        prev_max_radius = collider.max_particle_radius
        prev_reach = collider.query_reach
        # Particle contacts measure distances from the particle surface, one radius closer than its center
        query_gap = gap if gap is not None else self._default_query_distance()
        collider.query_max_dist = query_gap
        collider.max_particle_radius = self._contact_max_particle_radius()
        collider.query_reach = query_gap

        self._last_step_data.require_collider_previous_position(state_in.body_q)
        try:
            wp.launch(
                project_outside_collider,
                dim=state_in.particle_count,
                inputs=[
                    state_in.particle_q,
                    state_in.particle_qd,
                    state_in.mpm.particle_qd_grad,
                    self._mpm_model.particle_flags
                    if self._particle_activity is None
                    else self._particle_activity.advect_flags,
                    self.model.particle_mass,
                    self._particle_environment,
                    self._mpm_model.collider,
                    state_in.body_q,
                    state_in.body_qd if self.collider_velocity_mode == "forward" else None,
                    self._last_step_data.body_q_prev if self.collider_velocity_mode == "backward" else None,
                    dt,
                    # Particle contacts keep particles one radius from collider surfaces
                    self._mpm_model.particle_radius if self.collider_basis[:3] == "pic" else None,
                ],
                outputs=[
                    state_out.particle_q,
                    state_out.particle_qd,
                    state_out.mpm.particle_qd_grad,
                ],
                device=state_in.particle_q.device,
            )
        finally:
            collider.query_max_dist = prev_gap
            collider.max_particle_radius = prev_max_radius
            collider.query_reach = prev_reach

    def update_particle_frames(
        self,
        state_prev: newton.State,
        state: newton.State,
        dt: float,
        min_stretch: float = 0.25,
        max_stretch: float = 2.0,
    ) -> None:
        """Update per-particle deformation frames for rendering and projection.

        Integrates the particle deformation gradient using the velocity gradient
        and clamps its principal stretches to the provided bounds for
        robustness. Inactive particles keep their previous frame.
        """

        wp.launch(
            update_particle_frames,
            dim=state.particle_count,
            inputs=[
                dt,
                min_stretch,
                max_stretch,
                self._mpm_model.particle_flags
                if self._particle_activity is None
                else self._particle_activity.advect_flags,
                state.mpm.particle_qd_grad,
                state_prev.mpm.particle_transform,
                state.mpm.particle_transform,
                self._step_valid if self._device_guarded else None,
            ],
            device=state.mpm.particle_qd_grad.device,
        )

    def sample_render_grains(self, state: newton.State, grains_per_particle: int) -> wp.array2d[wp.vec3]:
        """Generate per-particle point samples used for high-resolution rendering.

        Args:
            state: Current Newton state providing particle positions.
            grains_per_particle: Number of grains to sample per particle.

        Returns:
            A ``wp.array`` with shape ``(num_particles, grains_per_particle)`` of
            type ``wp.vec3`` containing grain positions.
        """

        return sample_render_grains(state, self._mpm_model.particle_radius, grains_per_particle)

    def update_render_grains(
        self,
        state_prev: newton.State,
        state: newton.State,
        grains: wp.array2d[wp.vec3],
        dt: float,
    ) -> None:
        """Advect grain samples with the grid velocity and keep them inside the deformed particle.

        Args:
            state_prev: Previous state (t_n).
            state: Current state (t_{n+1}).
            grains: 2D array of grain positions per particle to be updated in place. See ``sample_render_grains``.
            dt: Time step duration.
        """

        with wp.ScopedDevice(grains.device):
            update_render_grains(
                state_prev,
                state,
                grains,
                self._mpm_model.particle_radius,
                dt,
                particle_environment=self._particle_environment,
                particle_flags=None if self._particle_activity is None else self._particle_activity.advect_flags,
                step_valid=self._step_valid if self._device_guarded else None,
                temporary_store=self.temporary_store,
            )

    def create_particle_surface(
        self,
        voxel_size: float | None = None,
        *,
        max_grid_cells: int | None = None,
        **kwargs,
    ) -> ParticleSurface:
        """Create a reusable particle surface extraction context.

        Args:
            voxel_size: Voxel size for the density grid [m].
                Defaults to ``0.45 * solver_voxel_size``.
            max_grid_cells: Maximum active sparse-grid cell count across all
                worlds. When set, extraction uses graph-capturable preallocated
                buffers. When ``None``, it uses tight sparse allocations.
            **kwargs: Forwarded to :class:`newton.geometry.ParticleSurface`.

        Returns:
            A :class:`newton.geometry.ParticleSurface` context for use with
            :meth:`extract_particle_surface`.
        """
        if voxel_size is None:
            voxel_size = self._mpm_model.voxel_size * 0.45
        world_count = max(self.model.world_count, 1)
        if "world_count" in kwargs and kwargs["world_count"] != world_count:
            raise ValueError(f"world_count must match the model world count ({world_count})")
        kwargs["world_count"] = world_count
        return ParticleSurface(
            voxel_size=voxel_size,
            max_grid_cells=max_grid_cells,
            device=self.model.device,
            **kwargs,
        )

    def extract_particle_surface(
        self,
        state: newton.State,
        surface: ParticleSurface,
        *,
        compute_normals: bool = True,
        extrapolate_into_colliders: bool = False,
        collider_extrapolation_depth: float | None = None,
        collider_extrapolation_onset: float = 0.0,
        collider_extrapolation_redistance_iterations: int = 1,
        particle_flags: wp.array[wp.int32] | None = None,
    ) -> ParticleSurface.ExtractionMesh:
        """Extract a triangle mesh from the current particle state.

        Args:
            state: Current simulation state.
            surface: Reusable extraction context from
                :meth:`create_particle_surface`.
            compute_normals: Whether to compute per-vertex normals.
            extrapolate_into_colliders: Mirror-extrapolate the particle SDF
                into collider interiors before meshing.  Requires
                a surface created with ``field_mode="sdf"``.
            collider_extrapolation_depth: Maximum distance [m] to extrapolate
                into colliders. Defaults to the smaller of
                four surface voxels and the allocated topology halo.
            collider_extrapolation_onset: Signed collider distance [m] where
                extrapolation starts.  ``0`` starts at the collider surface.
            collider_extrapolation_redistance_iterations: Number of
                redistancing iterations to apply after collider extrapolation.
                Set to 0 to disable redistancing.
            particle_flags: Optional per-particle flags selecting the active
                particles to surface.  Defaults to the model particle flags.

        Returns:
            Mesh buffers and device-resident logical counts.
        """
        if particle_flags is None:
            particle_flags = (
                self._mpm_model.particle_flags
                if self._particle_activity is None
                else self._particle_activity.base_flags
            )
        if extrapolate_into_colliders and surface.field_mode != "sdf":
            raise ValueError("Collider extrapolation requires ParticleSurface(field_mode='sdf')")

        if not extrapolate_into_colliders:
            return surface.extract(
                state.particle_q,
                radii=self._mpm_model.particle_radius,
                compute_normals=compute_normals,
                particle_flags=particle_flags,
                particle_world=self.model.particle_world if surface.world_count > 1 else None,
            )

        sparse_field = surface.update_field(
            state.particle_q,
            radii=self._mpm_model.particle_radius,
            particle_flags=particle_flags,
            particle_world=self.model.particle_world if surface.world_count > 1 else None,
        )
        if sparse_field is None:
            return surface.resurface(compute_normals=compute_normals)

        return extrapolate_surface_sdf_into_colliders(
            surface,
            self._mpm_model.collider,
            state.body_q,
            max_depth=collider_extrapolation_depth,
            onset=collider_extrapolation_onset,
            redistance_iterations=collider_extrapolation_redistance_iterations,
            compute_normals=compute_normals,
        )

    def _allocate_grid(
        self,
        positions: wp.array,
        particle_flags: wp.array,
        voxel_size: float,
        temporary_store: fem.TemporaryStore,
        padding_voxels: int = 0,
        *,
        point_environment: wp.array | None = None,
        particle_range_scale: int = 1,
    ):
        """Create a grid (sparse or dense) covering all particle positions.

        Uses a sparse ``Nanogrid`` when requested; otherwise computes an axis
        aligned bounding box and instantiates a dense ``Grid3D`` with optional
        padding in voxel units.

        Args:
            positions: Particle positions to bound.
            particle_flags: Per-particle flags; inactive particles are excluded from bounds.
            voxel_size: Grid voxel edge length.
            temporary_store: Temporary storage for intermediate buffers.
            padding_voxels: Additional empty voxels to add around the bounds.

        Returns:
            A geometry partition suitable for FEM field assembly.
        """
        if point_environment is None:
            point_environment = self._particle_environment
        with self._timer("Allocate grid"):
            if self.grid_type == "sparse":
                point_mask = self._update_grid_point_mask(positions, particle_flags)
                if self._separate_worlds:
                    if self._sparse_rebuildable:
                        if self._grid_status is None:
                            self._grid_status = wp.zeros(1, dtype=wp.uint32, device=positions.device)
                            self._grid_accumulated_status = wp.zeros(1, dtype=wp.uint32, device=positions.device)
                        guard_cells = 3
                        capacity_kwargs = _rebuild_capacity(
                            positions,
                            voxel_size,
                            16.0,
                            self.max_active_cell_count,
                            point_mask=point_mask,
                            point_environment=point_environment,
                            environment_count=self._environment_count,
                            guard_cells=guard_cells,
                            temporary_store=temporary_store,
                            max_leaf_node_count=self.max_leaf_node_count,
                            max_lower_node_count=self.max_lower_node_count,
                            max_upper_node_count=self.max_upper_node_count,
                        )
                        grid = fem.Nanogrid.from_environment_voxels(
                            positions,
                            point_environment,
                            self._environment_count,
                            point_mask=point_mask,
                            voxel_size=voxel_size,
                            temporary_store=temporary_store,
                            device=positions.device,
                            rebuildable=True,
                            status=self._grid_status,
                            **capacity_kwargs,
                        )
                        self.check_sparse_grid_rebuild_status()
                    else:
                        cell_ijks = [
                            voxel_coordinates(
                                positions[begin * particle_range_scale : end * particle_range_scale],
                                voxel_size,
                                padding_voxels=padding_voxels,
                                point_mask=point_mask[begin * particle_range_scale : end * particle_range_scale],
                            )
                            if begin != end
                            else wp.empty(0, dtype=wp.vec3i, device=positions.device)
                            for begin, end in self._particle_world_ranges
                        ]
                        cell_count = sum(cell_ijk.shape[0] for cell_ijk in cell_ijks)
                        cell_ijk = wp.empty(cell_count, dtype=wp.vec3i, device=positions.device)
                        cell_environment = wp.empty(cell_count, dtype=wp.int32, device=positions.device)
                        cell_offset = 0
                        for environment, environment_cell_ijk in enumerate(cell_ijks):
                            environment_cell_count = environment_cell_ijk.shape[0]
                            if environment_cell_count:
                                wp.copy(
                                    cell_ijk,
                                    environment_cell_ijk,
                                    dest_offset=cell_offset,
                                    count=environment_cell_count,
                                )
                                cell_environment[cell_offset : cell_offset + environment_cell_count].fill_(environment)
                            cell_offset += environment_cell_count
                        if cell_count == 0:
                            # FEM requires one cell even when every particle is inactive.
                            cell_ijk = wp.zeros(1, dtype=wp.vec3i, device=positions.device)
                            cell_environment = wp.zeros(1, dtype=wp.int32, device=positions.device)
                        grid = fem.Nanogrid.from_environment_voxels(
                            cell_ijk,
                            cell_environment,
                            self._environment_count,
                            voxel_size=voxel_size,
                            temporary_store=temporary_store,
                            device=positions.device,
                        )
                else:
                    if self._sparse_rebuildable:
                        if self._grid_status is None:
                            self._grid_status = wp.zeros(1, dtype=wp.uint32, device=positions.device)
                            self._grid_accumulated_status = wp.zeros(1, dtype=wp.uint32, device=positions.device)
                    volume = allocate_by_voxels(
                        positions,
                        voxel_size,
                        padding_voxels=padding_voxels,
                        rebuildable=self._sparse_rebuildable,
                        max_active_voxels=self.max_active_cell_count if self._sparse_rebuildable else None,
                        status=self._grid_status,
                        point_mask=point_mask,
                        max_leaf_node_count=self.max_leaf_node_count,
                        max_lower_node_count=self.max_lower_node_count,
                        max_upper_node_count=self.max_upper_node_count,
                    )
                    if self._sparse_rebuildable:
                        self.check_sparse_grid_rebuild_status()
                        grid = fem.Nanogrid(volume, temporary_store=temporary_store, rebuildable=True)
                    else:
                        if volume.get_voxel_count() == 0:
                            # Keep empty simulations valid without allocating around inactive particles.
                            volume = wp.Volume.allocate_by_voxels(
                                wp.zeros(1, dtype=wp.vec3i, device=positions.device), voxel_size=voxel_size
                            )
                        grid = fem.Nanogrid(volume, temporary_store=temporary_store)
            else:
                # Compute bounds and transfer to host
                device = positions.device
                if device.is_cuda:
                    min_dev = fem.borrow_temporary(temporary_store, shape=1, dtype=wp.vec3, device=device)
                    max_dev = fem.borrow_temporary(temporary_store, shape=1, dtype=wp.vec3, device=device)

                    min_dev.fill_(wp.vec3(INFINITY))
                    max_dev.fill_(wp.vec3(-INFINITY))

                    tile_size = 256
                    wp.launch(
                        compute_bounds,
                        dim=((positions.shape[0] + tile_size - 1) // tile_size, tile_size),
                        block_dim=tile_size,
                        inputs=[positions, particle_flags, min_dev, max_dev],
                        device=device,
                    )

                    min_host = fem.borrow_temporary(
                        temporary_store, shape=1, dtype=wp.vec3, device="cpu", pinned=device.is_cuda
                    )
                    max_host = fem.borrow_temporary(
                        temporary_store, shape=1, dtype=wp.vec3, device="cpu", pinned=device.is_cuda
                    )
                    wp.copy(src=min_dev, dest=min_host)
                    wp.copy(src=max_dev, dest=max_host)
                    wp.synchronize_stream()
                    bbox_min, bbox_max = min_host.numpy(), max_host.numpy()
                else:
                    bbox_min, bbox_max = np.min(positions.numpy(), axis=0), np.max(positions.numpy(), axis=0)

                # Round to nearest voxel
                grid_min = np.floor(bbox_min / voxel_size) - padding_voxels
                grid_max = np.ceil(bbox_max / voxel_size) + padding_voxels

                grid = fem.Grid3D(
                    bounds_lo=wp.vec3(grid_min * voxel_size),
                    bounds_hi=wp.vec3(grid_max * voxel_size),
                    res=wp.vec3i((grid_max - grid_min).astype(int)),
                    env_count=self._environment_count,
                )

        return grid

    def _update_grid_point_mask(
        self,
        positions: wp.array[wp.vec3],
        particle_flags: wp.array[wp.int32],
    ) -> wp.array[wp.int32]:
        if self._grid_point_mask is None:
            self._grid_point_mask = wp.empty(
                shape=particle_flags.shape,
                dtype=wp.int32,
                device=particle_flags.device,
            )
        elif self._grid_point_mask.shape != particle_flags.shape:
            raise RuntimeError("Implicit MPM particle count changed after sparse grid initialization")

        wp.launch(
            build_active_particle_mask,
            dim=particle_flags.shape[0],
            inputs=[positions, particle_flags, self._grid_point_mask],
            device=particle_flags.device,
        )
        return self._grid_point_mask

    def _create_geometry_partition(
        self,
        grid: fem.Geometry,
        positions: wp.array,
        particle_flags: wp.array,
        max_cell_count: int,
        point_environment: wp.array | None = None,
    ):
        """Create a geometry partition for the given positions."""

        active_cells = fem.borrow_temporary(self.temporary_store, shape=grid.cell_count(), dtype=int)
        active_cells.zero_()
        if self._separate_worlds:
            active_cell_integrand = mark_active_cells_by_environment
            active_cell_values = {
                "positions": positions,
                "particle_flags": particle_flags,
                "particle_environment": point_environment
                if point_environment is not None
                else self._particle_environment,
                "active_cells": active_cells,
            }
        else:
            active_cell_integrand = mark_active_cells
            active_cell_values = {
                "positions": positions,
                "particle_flags": particle_flags,
                "active_cells": active_cells,
            }
        fem.interpolate(
            active_cell_integrand,
            dim=positions.shape[0],
            at=fem.Cells(grid),
            values=active_cell_values,
            temporary_store=self.temporary_store,
        )

        partition = fem.ExplicitGeometryPartition(
            grid,
            cell_mask=active_cells,
            max_cell_count=max_cell_count,
            max_side_count=0,
            temporary_store=self.temporary_store,
        )
        if self._device_guarded:
            self._topology_partition = partition
            self._topology_mask = wp.empty_like(active_cells)
            self._topology_previous_mask = wp.clone(active_cells)
            self._topology_mark_kernel = _make_topology_mask_kernel(grid, self._separate_worlds)
        active_cells.release()

        return partition

    def _rebuild_scratchpad(self, pic: fem.PicQuadrature):
        """(Re)create function spaces and allocate per-step temporaries.

        Allocates the grid based on current particle positions, rebuilds
        velocity and strain spaces as needed, configures collision data, and
        optionally computes a Gauss-Seidel coloring for the strain nodes.
        """

        scratch = self._scratchpad

        with self._timer("Scratchpad"):
            scratch.rebuild_function_spaces(
                pic,
                strain_basis_str=self.strain_basis,
                velocity_basis_str=self.velocity_basis,
                collider_basis_str=self.collider_basis,
                max_cell_count=self.max_active_cell_count,
                environment_first=self._separate_worlds,
                contact_pic=scratch.contact_pic,
                topology_changed=self._topology_changed if self.reuse_grid_topology else None,
                temporary_store=self.temporary_store,
            )

            scratch.allocate_temporaries(
                collider_count=self._mpm_model.collider.collider_mesh.shape[0],
                has_compliant_bodies=self._mpm_model.has_compliant_colliders,
                has_compliance=self._mpm_model.enable_compliance,
                has_critical_offset=self._mpm_model.critical_fraction > 0.0,
                max_colors=self._max_colors(),
                temporary_store=self.temporary_store,
            )

            if self.coloring:
                if scratch._persistent_colors:
                    _capture_cached(self._topology_changed, lambda: self._compute_coloring(pic, scratch=scratch))
                else:
                    self._compute_coloring(pic, scratch=scratch)

        return scratch

    def _record_validity(self):
        if not self._device_guarded:
            return
        wp.launch(
            _record_step_validity,
            dim=1,
            inputs=[
                self._grid_status,
                self._grid_accumulated_status,
                None if self._particle_working_set is None else self._particle_working_set.overflow,
                self._step_status,
                self._step_valid,
            ],
            device=self.model.device,
        )

    def _update_topology_cache(self, grid, positions, flags, environments):
        def mark():
            wp.launch(
                self._topology_mark_kernel,
                dim=positions.shape[0],
                inputs=[
                    grid.cell_arg_value(positions.device),
                    positions,
                    flags,
                    environments,
                    self._topology_mask,
                    self._topology_changed,
                ],
                device=positions.device,
            )

        if self.reuse_grid_topology:
            wp.copy(self._topology_changed, self._topology_invalid)
            self._topology_mask.zero_()
            mark()
            wp.launch(
                _compare_topology_masks,
                dim=self._topology_mask.shape[0],
                inputs=[self._topology_mask, self._topology_previous_mask, self._topology_changed],
                device=positions.device,
            )
        else:
            self._topology_changed.fill_(1)

        def rebuild():
            grid.rebuild(
                positions,
                point_envs=environments,
                status=self._grid_status,
                point_mask=self._update_grid_point_mask(positions, flags),
            )
            wp.launch(
                record_volume_rebuild_status,
                dim=1,
                inputs=[self._grid_status, self._grid_accumulated_status],
                device=positions.device,
            )
            self._record_validity()

            def partition():
                self._topology_mask.zero_()
                mark()
                self._topology_partition.rebuild(self._topology_mask, temporary_store=self.temporary_store)
                if self.reuse_grid_topology:
                    wp.copy(self._topology_previous_mask, self._topology_mask)
                    self._topology_invalid.zero_()

            self._run_if_valid(partition)

        _capture_cached(self._topology_changed, rebuild)
        return self._topology_partition

    def _prepare_particle_grid(self, positions: wp.array):
        """Rebuild the grid and grid partition around particles, then assign particles to grid cells."""

        grid_positions, grid_flags, grid_environment, point_stride = self._grid_points(positions)

        # Rebuild grid

        # The fixed grid and the rebuildable sparse grid both persist across steps: the
        # fixed grid is static, the sparse grid is refreshed in place from the current
        # particles. Plain sparse (no rebuild support) reallocates the grid each step.
        if self._scratchpad.grid is not None and (self.grid_type == "fixed" or self._sparse_rebuildable):
            grid = self._scratchpad.grid
            if self._sparse_rebuildable and not self._device_guarded:
                point_mask = self._update_grid_point_mask(grid_positions, grid_flags)
                grid.rebuild(
                    grid_positions,
                    point_envs=grid_environment,
                    status=self._grid_status,
                    point_mask=point_mask,
                )
                wp.launch(
                    record_volume_rebuild_status,
                    dim=1,
                    inputs=[self._grid_status, self._grid_accumulated_status],
                    device=positions.device,
                )
        else:
            grid = self._allocate_grid(
                grid_positions,
                grid_flags,
                voxel_size=self._mpm_model.voxel_size,
                temporary_store=self.temporary_store,
                padding_voxels=self.grid_padding,
                point_environment=grid_environment,
                particle_range_scale=point_stride,
            )

        # Build active partition. Plain sparse uses the whole grid; fixed and rebuildable
        # sparse use a capacity-bounded partition that masks to the active cells (the
        # rebuildable grid's cell buffers are capacity-sized and include unused slots).
        with self._timer("Build active partition"):
            if self._topology_partition is not None:
                geo_partition = self._update_topology_cache(grid, grid_positions, grid_flags, grid_environment)
            elif self.grid_type == "sparse" and not self._sparse_rebuildable:
                max_cell_count = -1
                geo_partition = grid
            else:
                max_cell_count = self.max_active_cell_count
                geo_partition = self._create_geometry_partition(
                    grid, grid_positions, grid_flags, max_cell_count, grid_environment
                )

        self._record_validity()
        return grid_positions, grid_flags, grid_environment, geo_partition

    def _bin_particles(self, positions, grid_positions, grid_flags, grid_environment, geo_partition):
        # Bin particles to grid cells
        with self._timer("Bin particles"):
            domain = fem.Cells(geo_partition)

            # Whole-grid sparse domains use identical geometry and domain indices; fixed and
            # rebuildable grids have explicit partitions that require domain indices.
            use_domain_element_indices = not (
                self._separate_worlds and self.grid_type == "sparse" and not self._sparse_rebuildable
            )
            self._scratchpad.pic_domain_element_indices = use_domain_element_indices

            if self.gimp:
                particle_locations = self._particle_grid_locations_gimp(
                    domain,
                    positions,
                    self._mpm_model.particle_radius,
                    self._mpm_model.voxel_size,
                    self._particle_environment,
                )
                pic = fem.PicQuadrature(
                    domain=domain,
                    positions=particle_locations,
                    measures=self._mpm_model.particle_volume,
                    temporary_store=self.temporary_store,
                    use_domain_element_indices=use_domain_element_indices,
                )
                self._scratchpad.particle_cells = particle_locations[0]
                center_pic = None
                if self.collider_basis[:3] == "pic" or "particle" in self._density_measurements():
                    center_pic = fem.PicQuadrature(
                        domain=domain,
                        positions=self._particle_cell_locations(
                            domain, positions, self._particle_environment, self._mpm_model.particle_flags
                        ),
                        measures=self._mpm_model.particle_volume,
                        temporary_store=self.temporary_store,
                        use_domain_element_indices=use_domain_element_indices,
                    )
                if self.collider_basis[:3] == "pic":
                    self._scratchpad.contact_pic = center_pic
                # Particle-centered density measurements gather neighbors through one point per particle center
                self._scratchpad.density_pic = center_pic
            else:
                working_set = self._particle_working_set
                if working_set is None:
                    # Inactive points must not become point-basis nodes: a
                    # coincident inactive point otherwise duplicates an active
                    # radial basis function even when transfer integrands mask it.
                    particle_locations = self._particle_cell_locations(
                        domain, positions, self._particle_environment, self._mpm_model.particle_flags
                    )
                    self._scratchpad.particle_cells = particle_locations[0].reshape((-1, 1))
                    pic = fem.PicQuadrature(
                        domain=domain,
                        positions=particle_locations,
                        measures=self._mpm_model.particle_volume,
                        temporary_store=self.temporary_store,
                        use_domain_element_indices=use_domain_element_indices,
                    )
                else:
                    particle_locations = self._particle_cell_locations(
                        domain, grid_positions, grid_environment, grid_flags
                    )
                    working_set.particle_cells.fill_(fem.NULL_ELEMENT_INDEX)
                    wp.launch(
                        scatter_particle_cell_indices,
                        dim=working_set.indices.shape[0],
                        inputs=[
                            working_set.indices,
                            working_set.flags,
                            particle_locations[0],
                            working_set.particle_cells,
                        ],
                        device=positions.device,
                    )
                    self._scratchpad.particle_cells = working_set.particle_cells.reshape((-1, 1))
                    pic = _CompactPicQuadrature(
                        domain=domain,
                        positions=particle_locations,
                        measures=working_set.volumes,
                        particle_indices=working_set.indices,
                        particle_count=self._initial_particle_count,
                        temporary_store=self.temporary_store,
                        use_domain_element_indices=use_domain_element_indices,
                    )
                self._scratchpad.density_pic = pic

        return pic

    def _particles_to_cells(self, positions: wp.array) -> fem.PicQuadrature:
        return self._bin_particles(positions, *self._prepare_particle_grid(positions))

    def _grid_points(self, positions: wp.array):
        """Points whose cells are activated: particle centers, or the corners of the GIMP particle domains."""
        flags = self._mpm_model.particle_flags
        working_set = self._particle_working_set
        if working_set is not None:
            working_set.changed.zero_()
            if working_set.page_size:
                wp.launch(
                    update_particle_page_mask,
                    dim=working_set.page_mask.shape[0],
                    inputs=[
                        positions,
                        flags,
                        working_set.page_size,
                        working_set.mask,
                        working_set.page_mask,
                        working_set.changed,
                    ],
                    device=positions.device,
                )
                membership = working_set.page_mask
                indices = working_set.pages
            else:
                wp.launch(
                    _detect_working_membership,
                    dim=positions.shape[0],
                    inputs=[positions, flags, working_set.mask, working_set.changed],
                    device=positions.device,
                )
                membership = working_set.mask
                indices = working_set.indices
            stride = working_set.page_size or 1

            def compact():
                wp.utils.array_scan(membership, working_set.offsets, inclusive=False)
                wp.launch(
                    count_particle_working_set,
                    dim=1,
                    inputs=[
                        membership,
                        working_set.offsets,
                        working_set.indices.shape[0],
                        stride,
                        working_set.count,
                        working_set.overflow,
                    ],
                    device=positions.device,
                )
                wp.launch(
                    compact_particle_indices,
                    dim=membership.shape[0],
                    inputs=[membership, working_set.offsets, working_set.count, indices, stride],
                    device=positions.device,
                )
                if working_set.page_size:
                    wp.launch(
                        expand_particle_pages,
                        dim=working_set.indices.shape[0],
                        inputs=[
                            working_set.pages,
                            working_set.count,
                            working_set.page_size,
                            positions.shape[0],
                            working_set.indices,
                        ],
                        device=positions.device,
                    )

            _capture_cached(working_set.changed, compact)
            wp.launch(
                gather_particle_working_set,
                dim=working_set.indices.shape[0],
                inputs=[
                    positions,
                    flags,
                    self._mpm_model.particle_volume,
                    self._particle_environment,
                    working_set.indices,
                    working_set.mask,
                    working_set.count,
                    working_set.overflow,
                    working_set.positions,
                    working_set.flags,
                    working_set.volumes,
                    working_set.environments,
                ],
                device=positions.device,
            )
            return working_set.positions, working_set.flags, working_set.environments, 1
        if not self.gimp:
            return positions, flags, self._particle_environment, 1

        count = positions.shape[0]
        device = positions.device
        corners = fem.borrow_temporary(self.temporary_store, shape=8 * count, dtype=wp.vec3, device=device)
        corner_flags = fem.borrow_temporary(self.temporary_store, shape=8 * count, dtype=wp.int32, device=device)
        corner_environment = (
            None
            if self._particle_environment is None
            else fem.borrow_temporary(self.temporary_store, shape=8 * count, dtype=int, device=device)
        )
        self._scratchpad.gimp_domain_corners = (corners, corner_flags, corner_environment)
        wp.launch(
            gimp_domain_corners,
            dim=(count, 8),
            inputs=[
                positions,
                self._mpm_model.particle_radius,
                flags,
                self._particle_environment,
                self._mpm_model.voxel_size,
            ],
            outputs=[corners, corner_flags, corner_environment],
            device=device,
        )
        return corners, corner_flags, corner_environment, 8

    def _particle_cell_locations(
        self,
        domain: fem.GeometryDomain,
        positions: wp.array,
        particle_environment: wp.array | None,
        particle_flags: wp.array | None = None,
    ):
        """Bin particle centers to the cells containing them; particles outside every cell are left unbinned."""

        cell_lookup = domain.element_partition_lookup
        cell_coordinates = domain.element_coordinates
        separate_worlds = self._separate_worlds

        @fem.cache.dynamic_kernel(suffix=f"{domain.name}_{'isolated' if separate_worlds else 'shared'}_inside")
        def particle_locations(
            cell_arg_value: domain.ElementArg,
            domain_index_arg_value: domain.ElementIndexArg,
            positions: wp.array[wp.vec3],
            particle_environment: wp.array[int],
            particle_flags: wp.array[int],
            cell_index: wp.array[fem.ElementIndex],
            cell_coords: wp.array[fem.Coords],
        ):
            p = wp.tid()
            cell_index[p] = fem.NULL_ELEMENT_INDEX
            cell_coords[p] = fem.Coords(fem.OUTSIDE)
            if not particle_flags or particle_flags[p] & newton.ParticleFlags.ACTIVE:
                domain_arg = domain.DomainArg(cell_arg_value, domain_index_arg_value)
                if wp.static(separate_worlds):
                    sample = cell_lookup(domain_arg, positions[p], int(particle_environment[p]))
                else:
                    sample = cell_lookup(domain_arg, positions[p])
                if sample.element_index != fem.NULL_ELEMENT_INDEX:
                    # Lookups clamp outside points to boundary cells, where coordinates extrapolate.
                    coords = cell_coordinates(cell_arg_value, sample.element_index, positions[p])
                    if wp.min(coords) >= 0.0 and wp.max(coords) <= 1.0:
                        cell_index[p] = domain.element_partition_index(domain_index_arg_value, sample.element_index)
                        cell_coords[p] = coords

        device = positions.device
        cell_indices = fem.borrow_temporary(self.temporary_store, shape=positions.shape, dtype=fem.ElementIndex)
        cell_coords = fem.borrow_temporary(self.temporary_store, shape=positions.shape, dtype=fem.Coords)
        wp.launch(
            particle_locations,
            dim=positions.shape[0],
            inputs=[
                domain.element_arg_value(device=device),
                domain.element_index_arg_value(device=device),
                positions,
                particle_environment,
                particle_flags,
            ],
            outputs=[cell_indices, cell_coords],
            device=device,
        )
        return cell_indices, cell_coords

    def _particle_grid_locations_gimp(
        self,
        domain: fem.GeometryDomain,
        positions: wp.array,
        particle_radius: wp.array,
        voxel_size: float,
        particle_environment: wp.array | None,
    ):
        """Split each particle's cubic domain over the cells it overlaps (uGIMP).

        The domain is the cube with the particle diameter, capped at one voxel so that it spans at most two cells
        per axis. Each overlapped cell receives the overlap volume fraction, with its quadrature point at the overlap
        centroid, which integrates multilinear shape functions and their gradients exactly over the domain.
        """

        cell_lookup = domain.element_partition_lookup
        separate_worlds = self._separate_worlds
        grid_offset = 0.5 if self.grid_type == "sparse" else 0.0

        @fem.cache.dynamic_kernel(suffix=f"{domain.name}_{'isolated' if separate_worlds else 'shared'}_overlap")
        def particle_locations_gimp(
            cell_arg_value: domain.ElementArg,
            domain_index_arg_value: domain.ElementIndexArg,
            positions: wp.array[wp.vec3],
            particle_radius: wp.array[float],
            particle_environment: wp.array[int],
            particle_flags: wp.array[int],
            voxel_size: float,
            cell_index: wp.array2d[fem.ElementIndex],
            cell_coords: wp.array2d[fem.Coords],
            cell_fractions: wp.array2d[float],
        ):
            p = wp.tid()
            if ~particle_flags[p] & newton.ParticleFlags.ACTIVE:
                return
            domain_arg = domain.DomainArg(cell_arg_value, domain_index_arg_value)
            center = positions[p]

            if wp.static(separate_worlds):
                home = cell_lookup(domain_arg, center, int(particle_environment[p]))
            else:
                home = cell_lookup(domain_arg, center)
            if home.element_index == fem.NULL_ELEMENT_INDEX:
                return

            uc = home.element_coords
            size = 2.0 * gimp_half_size(particle_radius[p], voxel_size) / voxel_size
            if size <= 0.0:
                cell_index[p, 0] = domain.element_partition_index(domain_index_arg_value, home.element_index)
                cell_coords[p, 0] = uc
                cell_fractions[p, 0] = 1.0
                return

            # Per axis, the domain [lo, hi] (home-cell coordinates) splits at most once, at `split`:
            # segment 0 is [lo, split] and segment 1 is [split, hi], one of them in a neighbor cell.
            lo = uc - wp.vec3(0.5 * size)
            hi = uc + wp.vec3(0.5 * size)
            split = wp.vec3()
            for a in range(3):
                split[a] = wp.where(lo[a] < 0.0, 0.0, wp.where(hi[a] > 1.0, 1.0, hi[a]))

            # Cell origins are integer grid coordinates; round away lookup roundoff.
            origin = center / voxel_size - uc + wp.vec3(grid_offset)
            home_ijk = wp.vec3i(int(wp.round(origin[0])), int(wp.round(origin[1])), int(wp.round(origin[2])))

            tot_weight = float(0.0)
            for combo in range(8):
                weight = float(1.0)
                centroid = wp.vec3()
                for a in range(3):
                    if (combo >> a) & 1 == 0:
                        weight *= (split[a] - lo[a]) / size
                        centroid[a] = 0.5 * (lo[a] + split[a])
                    else:
                        weight *= (hi[a] - split[a]) / size
                        centroid[a] = 0.5 * (split[a] + hi[a])
                if weight <= GIMP_MIN_OVERLAP_FRACTION:
                    continue

                # Grid cells are axis-aligned cubes of edge voxel_size
                pos = center + voxel_size * (centroid - uc)
                if wp.static(separate_worlds):
                    sample = cell_lookup(domain_arg, pos, int(particle_environment[p]))
                else:
                    sample = cell_lookup(domain_arg, pos)

                # Lookups outside the active cells snap onto a cell face; those parts are left out
                coords = sample.element_coords
                if sample.element_index == fem.NULL_ELEMENT_INDEX or wp.min(coords) <= 0.0 or wp.max(coords) >= 1.0:
                    continue

                # Slot = parity of the overlapped cell's index along each axis: distinct for the (at most two
                # per axis) cells a domain overlaps, and unchanged while the particle keeps overlapping a cell.
                # The cell is the home cell plus the exact segment offset, independent of centroid rounding.
                ijk = home_ijk
                for a in range(3):
                    bit = (combo >> a) & 1
                    if lo[a] < 0.0:
                        ijk[a] = home_ijk[a] + bit - 1
                    elif hi[a] > 1.0:
                        ijk[a] = home_ijk[a] + bit
                slot = ((ijk[0] & 1) << 2) | ((ijk[1] & 1) << 1) | (ijk[2] & 1)
                cell_index[p, slot] = domain.element_partition_index(domain_index_arg_value, sample.element_index)
                cell_coords[p, slot] = coords
                cell_fractions[p, slot] = weight
                tot_weight += weight

            for k in range(8):
                if cell_index[p, k] != fem.NULL_ELEMENT_INDEX:
                    cell_fractions[p, k] /= tot_weight

        device = positions.device

        cell_indices = fem.borrow_temporary(self.temporary_store, shape=(positions.shape[0], 8), dtype=fem.ElementIndex)
        cell_coords = fem.borrow_temporary(self.temporary_store, shape=(positions.shape[0], 8), dtype=fem.Coords)
        cell_fractions = fem.borrow_temporary(self.temporary_store, shape=(positions.shape[0], 8), dtype=float)

        cell_indices.fill_(fem.NULL_ELEMENT_INDEX)

        wp.launch(
            particle_locations_gimp,
            dim=positions.shape[0],
            inputs=[
                domain.element_arg_value(device=device),
                domain.element_index_arg_value(device=device),
                positions,
                particle_radius,
                particle_environment,
                self._mpm_model.particle_flags,
                voxel_size,
                cell_indices,
                cell_coords,
                cell_fractions,
            ],
            device=device,
        )

        return cell_indices, cell_coords, cell_fractions

    def _step_impl(
        self,
        state_in: newton.State,
        state_out: newton.State,
        dt: float,
        pic: fem.PicQuadrature,
        scratch: ImplicitMPMScratchpad,
        collider_body_qd: wp.array[wp.spatial_vector] | None,
    ):
        """Single implicit MPM step: bin, rasterize, assemble, solve, advect.

        Executes the full pipeline for one time step, including particle
        binning, collider rasterization, RHS assembly, strain/compliance matrix
        computation, warm-starting, coupled rheology/contact solve, strain
        updates, and particle advection.

        Args:
            state_in: Input state at the beginning of the timestep.
            state_out: Output state to write to.
            dt: Timestep length.
            pic: Particle-in-cell quadrature data.
            scratch: Scratchpad for temporary storage.
            collider_body_qd: Collider body velocities for this step [m/s, rad/s].
        """

        cell_volume = self._mpm_model.voxel_size**3
        inv_cell_volume = 1.0 / cell_volume

        mpm_model = self._mpm_model
        last_step_data = self._last_step_data

        self._require_collision_space_fields(scratch, last_step_data)
        self._require_velocity_space_fields(scratch, mpm_model.enable_compliance)

        # Rasterize colliders to discrete space
        self._rasterize_colliders(state_in, dt, last_step_data, scratch, pic, inv_cell_volume, collider_body_qd)

        # Velocity right-hand side and inverse mass matrix
        self._compute_unconstrained_velocity(state_in, dt, pic, scratch, inv_cell_volume)

        # Build collider rigidity matrix
        rigidity_operator = self._build_collider_rigidity_operator(state_in, scratch, cell_volume)

        self._require_strain_space_fields(scratch, last_step_data)

        # Build elasticity compliance matrix and right-hand-side
        self._build_elasticity_system(state_in, dt, pic, scratch, inv_cell_volume)

        # Build strain matrix and offset, setup yield surface parameters
        self._build_plasticity_system(state_in, dt, pic, scratch, inv_cell_volume)

        # Solve implicit system
        self._load_warmstart(state_in, last_step_data, scratch, pic, inv_cell_volume)

        # Solve implicit system
        # Keep _solve_graph alive until end of function as destruction may cause sync point
        _solve_graph = self._solve_rheology(scratch, rigidity_operator)

        self._save_for_next_warmstart(scratch, pic, last_step_data)

        # Update and advect particles
        self._update_particles(state_in, state_out, dt, pic, scratch)

        # Save data for next step or further processing
        self._save_data(state_in, scratch, last_step_data, state_out)

    def _compute_unconstrained_velocity(
        self,
        state_in: newton.State,
        dt: float,
        pic: fem.PicQuadrature,
        scratch: ImplicitMPMScratchpad,
        inv_cell_volume: float,
    ):
        """Compute the unconstrained (ballistic) velocity at grid nodes, as well as inverse mass matrix."""

        model = self.model
        mpm_model = self._mpm_model

        with self._timer("Unconstrained velocity"):
            velocity_int = fem.integrate(
                integrate_velocity,
                quadrature=pic,
                fields={"u": scratch.velocity_test},
                values={
                    "velocities": (
                        state_in.particle_qd
                        if self._particle_activity is None
                        else self._particle_activity.transfer_velocity
                    ),
                    "dt": dt,
                    "gravity": model.gravity,
                    "particle_world": model.particle_world,
                    "particle_f": state_in.particle_f,
                    "particle_inv_mass": model.particle_inv_mass,
                    "particle_density": mpm_model.particle_density,
                    "particle_flags": mpm_model.particle_flags,
                    "inv_cell_volume": inv_cell_volume,
                },
                output_dtype=wp.vec3,
                temporary_store=self.temporary_store,
            )

            if self.apic:
                fem.integrate(
                    integrate_velocity_apic,
                    quadrature=pic,
                    fields={"u": scratch.velocity_test},
                    values={
                        "velocity_gradients": (
                            state_in.mpm.particle_qd_grad
                            if self._particle_activity is None
                            else self._particle_activity.transfer_gradient
                        ),
                        "particle_density": mpm_model.particle_density,
                        "particle_flags": mpm_model.particle_flags,
                        "inv_cell_volume": inv_cell_volume,
                    },
                    output=velocity_int,
                    add=True,
                    temporary_store=self.temporary_store,
                )

            node_particle_mass = fem.integrate(
                integrate_mass,
                quadrature=pic,
                fields={"phi": scratch.fraction_test},
                values={
                    "inv_cell_volume": inv_cell_volume,
                    "particle_density": mpm_model.particle_density,
                    "particle_flags": mpm_model.particle_flags,
                },
                output_dtype=float,
                temporary_store=self.temporary_store,
            )

            drag = mpm_model.air_drag * dt

            wp.launch(
                free_velocity,
                dim=scratch.velocity_node_count,
                inputs=[
                    velocity_int,
                    node_particle_mass,
                    drag,
                ],
                outputs=[
                    scratch.inv_mass_matrix,
                    scratch.velocity_field.dof_values,
                ],
            )

    def _rasterize_colliders(
        self,
        state_in: newton.State,
        dt: float,
        last_step_data: LastStepData,
        scratch: ImplicitMPMScratchpad,
        pic: fem.PicQuadrature,
        inv_cell_volume: float,
        collider_body_qd: wp.array[wp.spatial_vector] | None,
    ):
        # Rasterize collider to grid
        collider_node_count = scratch.collider_node_count
        vel_node_count = scratch.velocity_node_count

        # Particle contacts close their gap in the rasterized velocity
        speculative = self.collider_basis[:3] == "pic"

        with self._timer("Rasterize collider"):
            # Rasterization, the rigidity operator, and force harvesting share this distance during the step
            self._mpm_model.collider.query_max_dist = self._collider_query_distance()
            self._mpm_model.collider.max_particle_radius = self._contact_max_particle_radius()
            self._mpm_model.collider.query_reach = self._collider_contact_reach()
            # volume associated to each collider node
            fem.integrate(
                integrate_fraction,
                fields={"phi": scratch.collider_fraction_test},
                values={"inv_cell_volume": inv_cell_volume},
                assembly="nodal",
                output=scratch.collider_node_volume,
                temporary_store=self.temporary_store,
            )

            # Point contacts keep their particle's radius from collider surfaces
            node_radii = None
            if speculative:
                node_radii = fem.borrow_temporary(self.temporary_store, shape=collider_node_count, dtype=float)
                wp.launch(
                    point_contact_radii,
                    dim=collider_node_count,
                    inputs=[
                        scratch.collider_fraction_test.space_restriction.space_partition.space_node_indices(),
                        scratch.collision_pic.cell_particle_indices,
                        self._mpm_model.particle_radius,
                    ],
                    outputs=[node_radii],
                )

            # rasterize sdf and properties to grid
            body_qd, body_q_prev = self._collider_body_motion(state_in, last_step_data, collider_body_qd)
            rasterize_collider(
                self._mpm_model.collider,
                state_in.body_q,
                body_qd,
                body_q_prev,
                self._mpm_model.voxel_size,
                dt,
                scratch.collider_fraction_test.space_restriction,
                scratch.collider_node_volume,
                scratch.collider_position_field,
                scratch.collider_distance_field,
                scratch.collider_normal_field,
                scratch.collider_velocity,
                scratch.collider_friction,
                scratch.collider_adhesion,
                scratch.collider_ids,
                temporary_store=self.temporary_store,
                node_environment_offsets=scratch.collider_environment_offsets,
                contact_gap=self._collider_contact_gap,
                node_radii=node_radii,
            )

            # normal interpolation
            if self.collider_normal_from_sdf_gradient:
                # Reflected-depth B-spline reconstruction of the collider distance at the cell vertices
                distance_gradients, distance_values = collider_distance_reflect(
                    scratch.grid,
                    self._mpm_model.collider,
                    state_in.body_q,
                    self._mpm_model.voxel_size,
                    scratch.collider_position_field.dof_values,
                    scratch.collider_environment_offsets,
                    self._separate_worlds,
                    scratch.collider_normal_field.dof_values,
                    scratch.collider_distance_field.dof_values,
                    node_radii,
                    self.temporary_store,
                )
                interpolate_collider_normals(
                    scratch.collider_distance_field,
                    scratch.collider_normal_field,
                    distance_gradients,
                    collider_velocity=scratch.collider_velocity,
                    dt=dt,
                    stop_distance=speculative_stop_distance(self._mpm_model.voxel_size),
                    node_radii=node_radii,
                    distance_values=distance_values if speculative else None,
                )

            if speculative and self.collider_contact_shielding:
                shield_pic = scratch.collision_pic
                shielded = fem.borrow_temporary(self.temporary_store, shape=collider_node_count, dtype=int)
                wp.launch(
                    make_shielded_contact_kernel(shield_pic),
                    dim=collider_node_count,
                    inputs=[
                        shield_pic.domain.geometry.cell_arg_value(self.model.device),
                        shield_pic.domain.element_index_arg_value(self.model.device),
                        shield_pic.cell_particle_offsets,
                        shield_pic.cell_particle_indices,
                        state_in.particle_q,
                        self._mpm_model.particle_radius,
                        self.model.particle_flags,
                        self._particle_environment,
                        scratch.collider_fraction_test.space_restriction.space_partition.space_node_indices(),
                        scratch.collider_position_field.dof_values,
                        scratch.collider_normal_field.dof_values,
                        scratch.collider_distance_field.dof_values,
                        scratch.collider_ids,
                        state_in.particle_qd,
                        self.model.gravity,
                        self.model.particle_world,
                        state_in.particle_f,
                        self.model.particle_inv_mass,
                        dt,
                        scratch.collider_velocity,
                        self._mpm_model.voxel_size,
                        shielded,
                    ],
                    device=self.model.device,
                )
                wp.launch(
                    drop_shielded_contacts,
                    dim=collider_node_count,
                    inputs=[
                        shielded,
                        scratch.collider_velocity,
                        scratch.collider_normal_field.dof_values,
                        scratch.collider_friction,
                        scratch.collider_adhesion,
                        scratch.collider_ids,
                    ],
                    device=self.model.device,
                )
                shielded.release()

            contact_nodes = scratch.gimp_particle_contact_nodes
            if contact_nodes is not None:
                contact_nodes.fill_(-1)
                wp.launch(
                    invert_point_particle_indices,
                    dim=scratch.collider_normal_field.space_partition.node_count(),
                    inputs=[
                        scratch.contact_pic.cell_particle_indices,
                        scratch.collider_normal_field.space_partition.space_node_indices(),
                        scratch.collider_normal_field.dof_values,
                        contact_nodes,
                    ],
                    device=self.model.device,
                )

            # Subgrid collisions
            if self.collider_basis != self.velocity_basis:
                #  Map from collider nodes to velocity nodes
                wps.bsr_set_zero(
                    scratch.collider_matrix, rows_of_blocks=collider_node_count, cols_of_blocks=vel_node_count
                )
                fem.interpolate(
                    collision_weight_field,
                    dest=scratch.collider_matrix,
                    dest_space=scratch.collider_fraction_test.space,
                    at=scratch.collider_fraction_test.space_restriction,
                    reduction="first",
                    fields={"trial": scratch.fraction_trial, "normal": scratch.collider_normal_field},
                    temporary_store=self.temporary_store,
                    # Preserve first-sample arithmetic.
                    bsr_options={"construction": "auto"} if self._use_local_contact_construction(scratch) else None,
                )

            if self._collider_recovery_time is not None:
                fraction = _recovery_fraction(self._collider_recovery_time, dt)
                if speculative:
                    wp.launch(
                        stabilize_collider_velocity,
                        dim=collider_node_count,
                        inputs=[
                            dt,
                            fraction,
                            scratch.collider_distance_field.dof_values,
                            scratch.collider_normal_field.dof_values,
                            scratch.collider_velocity,
                        ],
                    )
                else:
                    self._recover_grid_contact_penetration(state_in, dt, fraction, scratch, pic, inv_cell_volume)

    def _recover_grid_contact_penetration(
        self,
        state_in: newton.State,
        dt: float,
        fraction: float,
        scratch: ImplicitMPMScratchpad,
        pic: fem.PicQuadrature,
        inv_cell_volume: float,
    ):
        """Push grid contacts out by the average penetration of the particle centers they carry, weighted by particle
        volume and the nonnegative part of the node shape function."""
        penetration = fem.borrow_temporary(self.temporary_store, shape=state_in.particle_count, dtype=float)
        wp.launch(
            particle_collider_penetration,
            dim=state_in.particle_count,
            inputs=[
                state_in.particle_q,
                self._mpm_model.particle_flags,
                self._particle_environment,
                self._mpm_model.collider,
                state_in.body_q,
                None,
                None,
            ],
            outputs=[penetration],
        )
        # Generic assembly evaluates each node's shape function, which the nonnegative clamp of the weights needs
        node_penetration = fem.integrate(
            integrate_particle_scalar,
            quadrature=pic,
            assembly="generic",
            fields={"phi": scratch.collider_fraction_test},
            values={
                "inv_cell_volume": inv_cell_volume,
                "particle_flags": self._mpm_model.particle_flags,
                "values": penetration,
            },
            output_dtype=float,
            temporary_store=self.temporary_store,
        )
        node_volume = fem.integrate(
            integrate_particle_scalar,
            quadrature=pic,
            assembly="generic",
            fields={"phi": scratch.collider_fraction_test},
            values={
                "inv_cell_volume": inv_cell_volume,
                "particle_flags": self._mpm_model.particle_flags,
                "values": None,
            },
            output_dtype=float,
            temporary_store=self.temporary_store,
        )
        wp.launch(
            recover_node_penetration,
            dim=scratch.collider_node_count,
            inputs=[
                dt,
                fraction,
                node_penetration,
                node_volume,
                scratch.collider_normal_field.dof_values,
                scratch.collider_velocity,
            ],
        )
        node_penetration.release()
        node_volume.release()
        penetration.release()

    def _use_local_contact_construction(self, scratch: ImplicitMPMScratchpad) -> bool:
        """Prefer row compression for validated CUDA contact-map layouts."""
        # Compact maps with many inactive partition rows can still favor triplets,
        # even when Warp packs active-row candidate capacity.
        return (
            self.model.device.is_cuda
            and self.velocity_basis == "Q1"
            and self.collider_basis in ("S2", "S3")
            and scratch.collider_node_count <= scratch.collider_fraction_test.space_restriction.node_count()
        )

    def _build_collider_rigidity_operator(
        self,
        state_in: newton.State,
        scratch: ImplicitMPMScratchpad,
        cell_volume: float,
    ):
        has_compliant_colliders = self._mpm_model.min_collider_mass < INFINITY

        if not has_compliant_colliders:
            return None

        with self._timer("Collider compliance"):
            body_q = state_in.body_q
            if body_q is None:
                body_q = wp.empty(0, dtype=wp.transform, device=self.model.device)

            rigidity_operator = build_rigidity_operator(
                cell_volume=cell_volume,
                node_volumes=scratch.collider_node_volume,
                node_positions=scratch.collider_position_field.dof_values,
                collider=self._mpm_model.collider,
                body_q=body_q,
                body_mass=self._mpm_model.collider_body_mass,
                body_inv_inertia=self._mpm_model.collider_body_inv_inertia,
                particle_mass=self._mpm_model.model.particle_mass,
                collider_ids=scratch.collider_ids,
            )

        return rigidity_operator

    def _build_elasticity_system(
        self,
        state_in: newton.State,
        dt: float,
        pic: fem.PicQuadrature,
        scratch: ImplicitMPMScratchpad,
        inv_cell_volume: float,
    ):
        """Build the elasticity and compliance system."""

        mpm_model = self._mpm_model

        if not mpm_model.enable_compliance:
            scratch.elastic_strain_delta_field.dof_values.zero_()
            self._has_compliance = False
            return

        def assemble():
            self._assemble_elasticity_system(state_in.mpm.particle_elastic_strain, dt, pic, scratch, inv_cell_volume)

        with self._timer("Elasticity"):
            if self.model.device.is_capturing:
                # The rheology solve reuses the device flag to select its kernel variant.
                wp.capture_if(
                    mpm_model.has_compliant_particles,
                    on_true=assemble,
                    on_false=lambda: self._clear_elasticity_system(scratch),
                )
                self._has_compliance = mpm_model.has_compliant_particles
            else:
                # Single host read of the flag per step, shared with the rheology solve.
                self._has_compliance = bool(mpm_model.has_compliant_particles.numpy()[0])
                if self._has_compliance:
                    assemble()
                else:
                    self._clear_elasticity_system(scratch)

    def _warm_elasticity_temporaries(self, pic: fem.PicQuadrature):
        """Fill the elasticity temporary store by assembling the system once outside any graph capture."""
        # Identity strains keep the warm-up finite: the Hencky strain takes the log of singular values
        particle_elastic_strain = wp.full(self.model.particle_count, wp.mat33(np.eye(3)), dtype=wp.mat33)
        self._assemble_elasticity_system(particle_elastic_strain, 1.0, pic, self._scratchpad, 1.0)

    def _clear_elasticity_system(self, scratch: ImplicitMPMScratchpad):
        """Empty the compliance matrix and elastic strain, as for rigid particles."""
        scratch.elastic_strain_delta_field.dof_values.zero_()
        scratch.compliance_matrix.row_counts.zero_()

    def _assemble_elasticity_system(
        self,
        particle_elastic_strain: wp.array[wp.mat33],
        dt: float,
        pic: fem.PicQuadrature,
        scratch: ImplicitMPMScratchpad,
        inv_cell_volume: float,
    ):
        """Assemble the compliance matrix and elastic strain right-hand side.

        Runs in a conditional graph node, which cannot allocate: it writes the arrays reserved
        by :meth:`ImplicitMPMScratchpad.allocate_temporaries`, borrows its scratch buffers from
        the pool filled by :meth:`_warm_elasticity_temporaries`, and assembles the compliance
        matrix into its reserved padded storage.
        """
        mpm_model = self._mpm_model
        node_particle_volume = fem.integrate(
            integrate_active_fraction,
            quadrature=pic,
            fields={"phi": scratch.fraction_test},
            values={
                "inv_cell_volume": inv_cell_volume,
                "particle_flags": mpm_model.material_particle_flags,
            },
            output=scratch.velocity_node_particle_volume,
            temporary_store=self._elasticity_temporary_store,
        )

        elastic_parameters_int = fem.integrate(
            integrate_elastic_parameters,
            quadrature=pic,
            fields={"u": scratch.velocity_test},
            values={
                "material_parameters": mpm_model.material_parameters,
                "particle_flags": mpm_model.material_particle_flags,
                "inv_cell_volume": inv_cell_volume,
            },
            output=scratch.velocity_node_elastic_parameters,
            temporary_store=self._elasticity_temporary_store,
        )

        wp.launch(
            average_elastic_parameters,
            dim=scratch.elastic_parameters_field.space_partition.node_count(),
            inputs=[
                elastic_parameters_int,
                node_particle_volume,
                scratch.elastic_parameters_field.dof_values,
            ],
        )

        fem.integrate(
            strain_rhs,
            quadrature=pic,
            fields={
                "tau": scratch.sym_strain_test,
                "elastic_parameters": scratch.elastic_parameters_field,
            },
            values={
                "elastic_strains": particle_elastic_strain,
                "particle_flags": mpm_model.material_particle_flags,
                "inv_cell_volume": inv_cell_volume,
                "dt": dt,
            },
            temporary_store=self._elasticity_temporary_store,
            output=scratch.elastic_strain_delta_field.dof_values,
        )

        fem.integrate(
            compliance_form,
            quadrature=pic,
            fields={
                "tau": scratch.sym_strain_test,
                "sig": scratch.sym_strain_trial,
                "elastic_parameters": scratch.elastic_parameters_field,
            },
            values={
                "elastic_strains": particle_elastic_strain,
                "particle_flags": mpm_model.material_particle_flags,
                "inv_cell_volume": inv_cell_volume,
                "dt": dt,
            },
            output=scratch.compliance_matrix,
            temporary_store=self._elasticity_temporary_store,
            bsr_options={"construction": "row_compress", "capacity": "reuse", "topology": "padded"},
        )

    def _build_plasticity_system(
        self,
        state_in: newton.State,
        dt: float,
        pic: fem.PicQuadrature,
        scratch: ImplicitMPMScratchpad,
        inv_cell_volume: float,
    ):
        mpm_model = self._mpm_model

        # A full cell's inertial Delassus scale, dt^2 / (rho dx^2) for the densest material of each
        # environment, sets that environment's rheology regularization
        densities = mpm_model.environment_max_particle_density
        scratch.delassus_scale = wp.empty(shape=densities.shape, dtype=float)
        wp.launch(
            inertial_delassus_scale,
            dim=densities.shape,
            inputs=[densities, dt * dt / (self.voxel_size * self.voxel_size)],
            outputs=[scratch.delassus_scale],
        )

        with self._timer("Strain-node particle volumes"):
            fem.integrate(
                integrate_active_fraction,
                quadrature=pic,
                fields={"phi": scratch.divergence_test},
                values={
                    "inv_cell_volume": inv_cell_volume,
                    "particle_flags": mpm_model.material_particle_flags,
                },
                output=scratch.strain_node_particle_volume,
                temporary_store=self.temporary_store,
            )

        scratch.unilateral_strain_offset.zero_()
        if self._measures_density():
            self._build_density_strain_offset(state_in, scratch, pic, dt)

        # Strain jacobian
        with self._timer("Strain matrix"):
            fem.integrate(
                strain_delta_form,
                quadrature=pic,
                fields={
                    "u": scratch.velocity_trial,
                    "tau": scratch.divergence_test,
                },
                values={
                    "dt": dt,
                    "inv_cell_volume": inv_cell_volume,
                    "particle_flags": mpm_model.material_particle_flags,
                },
                output_dtype=float,
                output=scratch.strain_matrix,
                temporary_store=self.temporary_store,
                bsr_options={"prune_numerical_zeros": self._velocity_nodes_per_strain_sample < 0},
            )

        scratch.strain_basis_transform, scratch.strain_stress_transform = self._build_strain_basis_transform(
            pic, scratch, inv_cell_volume
        )
        with self._timer("Interpolated yield parameters"):
            integrand = integrate_yield_parameters
            fields = {"u": scratch.strain_yield_parameters_test}
            if scratch.strain_basis_transform is not None:
                integrand = integrate_transformed_yield_parameters
                fields["modes"] = scratch.strain_basis_transform_field
            moments = fem.integrate(
                integrand,
                quadrature=pic,
                fields=fields,
                values={
                    "particle_Jp": state_in.mpm.particle_Jp,
                    "material_parameters": mpm_model.material_parameters,
                    "particle_flags": mpm_model.material_particle_flags,
                    "inv_cell_volume": inv_cell_volume,
                    "dt": dt,
                },
                output_dtype=YieldMomentVec,
                assembly="generic",
                kernel_options={"max_unroll": 4, "enable_backward": False},
                temporary_store=self.temporary_store,
            )
            values = moments.view(dtype=float)
            parameters = values[:, :YIELD_PARAM_LENGTH]
            wp.launch(
                inverse_scale_vector,
                dim=(scratch.strain_node_count, YIELD_PARAM_LENGTH),
                inputs=[values[:, YIELD_PARAM_LENGTH:], parameters],
            )
            scratch.strain_yield_parameters_field.dof_values = parameters.view(YieldParamVec)

    def _contact_max_particle_radius(self) -> wp.array | None:
        """Largest particle radius on the device, which particle collider bases subtract from collider distances.

        Collider queries add it to their distance on the device, so captured graphs follow radius changes.
        """
        if self.collider_basis[:3] != "pic":
            return None
        return self._mpm_model.max_particle_radius

    def _default_query_distance(self) -> float:
        """Default closest-point query distance [m] from particle centers or surfaces: one cell diagonal."""
        return self._mpm_model.voxel_size * math.sqrt(3.0)

    def _collider_contact_reach(self) -> float:
        """Predictive contact gap or contact band [m], whichever is larger, measured from particle surfaces."""
        return max(self._collider_contact_gap, speculative_stop_distance(self._mpm_model.voxel_size))

    def _collider_query_distance(self) -> float:
        """Closest-point query distance [m] for collider rasterization, without the particle radius.

        Covers one cell diagonal and the contact reach. Particle collider bases also reach the
        largest particle radius plus the contact reach, evaluated on the device, see
        :meth:`_contact_max_particle_radius`.
        """
        return max(self._default_query_distance(), self._collider_contact_reach())

    def _measures_density(self) -> bool:
        """Whether critical packing or density feedback needs a density measurement."""
        return self._mpm_model.critical_fraction > 0.0 or self._volume_recovery_time is not None

    def _density_measurements(self) -> set[str]:
        """Measurements needed this step, among ``"grid"`` and ``"particle"``."""
        measurements = set()
        if self._mpm_model.critical_fraction > 0.0:
            measurements.add(self._critical_fraction_measurement)
        if self._volume_recovery_time is not None:
            measurements.add(self._volume_recovery_measurement)
        return measurements

    def _build_density_strain_offset(
        self,
        state_in: newton.State,
        scratch: ImplicitMPMScratchpad,
        pic: fem.PicQuadrature,
        dt: float,
    ):
        """Measure packing independently of the mass and strain quadrature.

        Each particle gets a measured and an available volume fraction from the measurement of
        each consumer: density feedback pushes overfilled particles apart, and the critical bound
        lets underfilled particles compress. The strain quadrature samples both offsets like the
        elastic strain, so they share the weights of the strain mass and stay bounded in every
        strain mode.
        """
        model = self._mpm_model
        device = state_in.particle_q.device
        particle_count = state_in.particle_q.shape[0]
        volumes = fem.borrow_temporary_like(model.material_particle_volume, self.temporary_store)
        wp.launch(
            deformed_particle_volumes,
            dim=volumes.shape[0],
            inputs=[model.material_particle_volume, state_in.mpm.particle_elastic_strain, volumes],
            device=device,
        )

        grid = scratch.grid
        environments = self._particle_environment if self._separate_worlds else None
        collider = model.collider
        old_query_distance = collider.query_max_dist
        # Wall masks need distances up to the cell half-diagonal
        collider.query_max_dist = max(old_query_distance, model.voxel_size)
        try:
            masks = fem.borrow_temporary(self.temporary_store, shape=grid.cell_count(), dtype=wp.uint32, device=device)
            collider_inputs = [collider, state_in.body_q, None, None, self._separate_worlds]
            wp.launch(
                make_free_box_mask_kernel(grid),
                dim=grid.cell_count(),
                inputs=[grid.cell_arg_value(device), *collider_inputs, model.voxel_size, masks],
                device=device,
            )

            fractions = {}
            for measurement in self._density_measurements():
                measured = fem.borrow_temporary(self.temporary_store, shape=particle_count, dtype=float, device=device)
                available = fem.borrow_temporary_like(measured, self.temporary_store)
                if measurement == "grid":
                    cell_values = fem.borrow_temporary(
                        self.temporary_store, shape=grid.cell_count(), dtype=float, device=device
                    )
                    cell_values.zero_()
                    wp.launch(
                        make_grid_volume_kernel(grid),
                        dim=particle_count,
                        inputs=[
                            grid.cell_arg_value(device),
                            state_in.particle_q,
                            volumes,
                            model.material_particle_flags,
                            environments,
                            model.voxel_size,
                            cell_values,
                        ],
                        device=device,
                    )
                    readback = make_grid_readback_kernel(grid)
                    readback_inputs = [
                        grid.cell_arg_value(device),
                        state_in.particle_q,
                        model.material_particle_flags,
                        environments,
                    ]
                    wp.launch(
                        readback,
                        dim=particle_count,
                        inputs=[*readback_inputs, cell_values, model.voxel_size, measured],
                        device=device,
                    )
                    wp.launch(
                        make_grid_capacity_kernel(grid),
                        dim=grid.cell_count(),
                        inputs=[grid.cell_arg_value(device), masks, *collider_inputs, model.voxel_size, cell_values],
                        device=device,
                    )
                    wp.launch(
                        readback,
                        dim=particle_count,
                        inputs=[*readback_inputs, cell_values, model.voxel_size, available],
                        device=device,
                    )
                else:
                    center_pic = scratch.density_pic
                    wp.launch(
                        make_particle_volume_kernel(center_pic),
                        dim=particle_count,
                        inputs=[
                            grid.cell_arg_value(device),
                            center_pic.domain.element_index_arg_value(device),
                            center_pic.cell_particle_offsets,
                            center_pic.cell_particle_indices,
                            state_in.particle_q,
                            volumes,
                            model.material_particle_flags,
                            environments,
                            model.voxel_size,
                            measured,
                        ],
                        device=device,
                    )
                    wp.launch(
                        make_particle_capacity_kernel(grid),
                        dim=particle_count,
                        inputs=[
                            grid.cell_arg_value(device),
                            state_in.particle_q,
                            model.material_particle_flags,
                            environments,
                            masks,
                            *collider_inputs,
                            model.voxel_size,
                            available,
                        ],
                        device=device,
                    )
                fractions[measurement] = (measured, available)
        finally:
            collider.query_max_dist = old_query_distance

        values = fem.borrow_temporary(self.temporary_store, shape=particle_count, dtype=float, device=device)
        laws = []
        if model.critical_fraction > 0.0:
            scratch.critical_strain_offset.zero_()
            laws.append(
                (
                    critical_offset_values,
                    self._critical_fraction_measurement,
                    (model.critical_fraction,),
                    scratch.critical_strain_offset,
                )
            )
        if self._volume_recovery_time is not None:
            laws.append(
                (
                    feedback_offset_values,
                    self._volume_recovery_measurement,
                    (_recovery_fraction(self._volume_recovery_time, dt), self._volume_recovery_target),
                    scratch.unilateral_strain_offset,
                )
            )
        for law, measurement, parameters, output in laws:
            measured, available = fractions[measurement]
            wp.launch(
                law,
                dim=particle_count,
                inputs=[measured, available, model.material_particle_flags, *parameters, values],
                device=device,
            )
            fem.integrate(
                point_density_offset,
                quadrature=pic,
                fields={"tau": scratch.divergence_test},
                values={
                    "values": values,
                    "flags": model.material_particle_flags,
                    "inv_cell_volume": 1.0 / model.voxel_size**3,
                },
                output=output,
                add=True,
                temporary_store=self.temporary_store,
            )

    def _build_strain_basis_transform(
        self,
        pic: fem.PicQuadrature,
        scratch: ImplicitMPMScratchpad,
        inv_cell_volume: float,
    ):
        if self.strain_basis[:3] == "pic":
            # Point nodes already hold their particle volumes from the strain-node integration.
            return None, None
        nodes_per_element = scratch.divergence_test.space.topology.MAX_NODES_PER_ELEMENT
        if scratch.strain_basis_transform_field is None:
            scratch.strain_node_particle_volume += EPSILON
            return None, None

        mass = fem.integrate(
            mass_form,
            quadrature=pic,
            fields={"p": scratch.divergence_test, "q": scratch.divergence_trial},
            values={
                "inv_cell_volume": inv_cell_volume,
                "particle_flags": self._mpm_model.material_particle_flags,
            },
            output_dtype=float,
        )
        mass_blocks = wps.bsr_copy(mass, block_shape=(nodes_per_element, nodes_per_element))
        transform = wp.empty((mass_blocks.nrow, nodes_per_element, nodes_per_element), dtype=float)
        stress_transform = wp.empty_like(transform)
        diagonal_mass = scratch.strain_node_particle_volume.reshape((-1, nodes_per_element))
        wp.launch(
            compute_nodal_diagonalization,
            dim=mass_blocks.nrow,
            inputs=[mass_blocks.offsets, mass_blocks.columns, mass_blocks.values, diagonal_mass],
            outputs=[diagonal_mass, transform, stress_transform],
        )
        modes = scratch.strain_basis_transform_field
        modes.dof_values = (
            transform.transpose((0, 2, 1)).contiguous().reshape((-1, nodes_per_element)).view(modes.dof_dtype)
        )
        return transform, stress_transform

    def _apply_strain_basis_transform(
        self,
        scratch: ImplicitMPMScratchpad,
        basis_transform: wp.array3d[float] | None,
        stress_transform: wp.array3d[float] | None,
    ):
        node_count = scratch.strain_node_count

        if basis_transform is not None:
            # Transform the assembled operators and their dual vectors.

            nodes_per_elt = basis_transform.shape[1]
            elt_count = basis_transform.shape[0]

            B = scratch.strain_matrix
            strain_mat_tmp = wp.empty_like(B.values)
            wp.launch(
                rotate_matrix_rows,
                dim=B.nnz,
                inputs=[basis_transform, B.offsets, B.columns, B.row_counts, B.values, strain_mat_tmp],
            )
            # Captured assembly retains this pointer; replacing it can free the
            # warm-up allocation before the first graph replay.
            wp.copy(B.values, strain_mat_tmp)

            C = scratch.compliance_matrix
            compliance_mat_tmp = wp.empty_like(C.values)
            wp.launch(
                rotate_matrix_rows,
                dim=C.nnz,
                inputs=[basis_transform, C.offsets, C.columns, C.row_counts, C.values, compliance_mat_tmp],
            )
            wp.launch(
                rotate_matrix_columns,
                dim=C.nnz,
                inputs=[basis_transform, C.offsets, C.columns, C.row_counts, compliance_mat_tmp, C.values],
            )

            rotate_vectors = make_rotate_vectors(nodes_per_elt)
            wp.launch_tiled(
                rotate_vectors,
                dim=elt_count,
                block_dim=32,
                inputs=[
                    basis_transform,
                    stress_transform if self._stress_warmstart != "particles" else basis_transform,
                    _as_2d_array(scratch.elastic_strain_delta_field.dof_values, shape=(node_count, 6), dtype=float),
                    _as_2d_array(scratch.stress_field.dof_values, shape=(node_count, 6), dtype=float),
                    _as_2d_array(scratch.unilateral_strain_offset, shape=(node_count, 1), dtype=float),
                ],
            )

        if scratch.critical_strain_offset is not None:
            wp.launch(
                add_critical_strain_offset,
                dim=node_count,
                inputs=[basis_transform, scratch.critical_strain_offset, scratch.unilateral_strain_offset],
            )

        M_diag = scratch.strain_node_particle_volume
        if self._stress_warmstart == "particles":
            # Particle stresses are integrated, need scale with inverse node volume

            wp.launch(
                inverse_scale_sym_tensor,
                dim=node_count,
                inputs=[M_diag, scratch.stress_field.dof_values],
            )

    def _unapply_strain_basis_transform(
        self,
        scratch: ImplicitMPMScratchpad,
        basis_transform: wp.array3d[float] | None,
    ):
        node_count = scratch.strain_node_count

        # Un-integrate strains by scaling with inverse node volume
        M_diag = scratch.strain_node_particle_volume
        if self._mpm_model.enable_compliance:
            wp.launch(
                inverse_scale_sym_tensor,
                dim=node_count,
                inputs=[M_diag, scratch.elastic_strain_delta_field.dof_values],
            )
        # The plastic strain feeds the hardening law, which any particle may enable at runtime.
        wp.launch(
            inverse_scale_sym_tensor,
            dim=node_count,
            inputs=[M_diag, scratch.plastic_strain_delta_field.dof_values],
        )

        if basis_transform is not None:
            # Reconstruct fields in the original nodal basis.

            elt_count = basis_transform.shape[0]
            nodes_per_elt = basis_transform.shape[1]

            inverse_rotate_vectors = make_inverse_rotate_vectors(nodes_per_elt)
            wp.launch_tiled(
                inverse_rotate_vectors,
                dim=elt_count,
                block_dim=32,
                inputs=[
                    basis_transform,
                    _as_2d_array(scratch.stress_field.dof_values, shape=(node_count, 6), dtype=float),
                    _as_2d_array(scratch.elastic_strain_delta_field.dof_values, shape=(node_count, 6), dtype=float),
                    _as_2d_array(scratch.plastic_strain_delta_field.dof_values, shape=(node_count, 6), dtype=float),
                ],
            )

    def _solve_rheology(
        self,
        scratch: ImplicitMPMScratchpad,
        rigidity_operator: tuple[wps.BsrMatrix, wps.BsrMatrix, wps.BsrMatrix] | None,
    ):
        basis_transform = scratch.strain_basis_transform
        self._apply_strain_basis_transform(scratch, basis_transform, scratch.strain_stress_transform)

        with self._timer("Strain solve"):
            momentum_data = MomentumData(
                inv_volume=scratch.inv_mass_matrix,
                velocity=scratch.velocity_field.dof_values,
                velocity_environment_offsets=scratch.velocity_environment_offsets,
            )
            rheology_data = RheologyData(
                strain_mat=scratch.strain_matrix,
                transposed_strain_mat=scratch.transposed_strain_matrix,
                compliance_mat=scratch.compliance_matrix,
                strain_node_volume=scratch.strain_node_particle_volume,
                yield_params=scratch.strain_yield_parameters_field.dof_values,
                unilateral_strain_offset=scratch.unilateral_strain_offset,
                color_offsets=scratch.color_offsets,
                color_blocks=scratch.color_indices,
                elastic_strain_delta=scratch.elastic_strain_delta_field.dof_values,
                plastic_strain_delta=scratch.plastic_strain_delta_field.dof_values,
                stress=scratch.stress_field.dof_values,
                strain_environment_offsets=scratch.strain_environment_offsets,
                has_viscosity=True,
                has_dilatancy=True,
                strain_velocity_node_count=-1 if self._separate_worlds else self._velocity_nodes_per_strain_sample,
                strain_nodes_per_cell=(
                    scratch.strain_nodes_per_element
                    if not self.strain_basis.startswith("pic") and _parse_grid_basis_name(self.strain_basis)[2]
                    else 0
                ),
                include_unconverged_strain=self.carry_residual_strain == "unconverged",
                has_compliance=self._has_compliance,
            )
            contact_temporaries = []
            contact_cell_offsets = None
            contact_cell_rows = None
            if self.gs_colored_contacts:
                contact_pic = scratch.collision_pic
                contact_cells = (
                    contact_pic.cell_indices
                    if self._particle_working_set is None
                    else self._particle_working_set.particle_cells
                )
                partition = scratch._strain_space_restriction.space_partition
                cell_count = partition.node_count() // scratch.strain_nodes_per_element
                node_count = scratch.collider_node_count
                contact_cell_offsets = fem.borrow_temporary(self.temporary_store, shape=cell_count + 1, dtype=int)
                keys = fem.borrow_temporary(self.temporary_store, shape=2 * node_count, dtype=int)
                contact_cell_rows = fem.borrow_temporary(self.temporary_store, shape=2 * node_count, dtype=int)
                contact_temporaries = [contact_cell_offsets, keys, contact_cell_rows]
                contact_cell_offsets.zero_()
                wp.launch(
                    make_contact_cell_keys_kernel(
                        contact_pic.domain,
                        partition,
                        scratch.strain_nodes_per_element,
                        scratch.pic_domain_element_indices,
                    ),
                    dim=node_count,
                    inputs=[
                        contact_pic.domain.element_index_arg_value(device=self.model.device),
                        partition.partition_arg_value(device=self.model.device),
                        scratch._collision_space_restriction.space_partition.space_node_indices(),
                        contact_pic.cell_particle_indices,
                        contact_cells,
                        scratch.collider_matrix.offsets,
                        keys,
                        contact_cell_rows,
                        contact_cell_offsets,
                    ],
                    device=self.model.device,
                )
                wp.utils.radix_sort_pairs(keys=keys, values=contact_cell_rows, count=node_count)
                wp.utils.array_scan(contact_cell_offsets, contact_cell_offsets, inclusive=True)
            collision_data = CollisionData(
                collider_mat=scratch.collider_matrix,
                transposed_collider_mat=scratch.transposed_collider_matrix,
                collider_friction=scratch.collider_friction,
                collider_adhesion=scratch.collider_adhesion,
                collider_normals=scratch.collider_normal_field.dof_values,
                collider_velocities=scratch.collider_velocity,
                rigidity_operator=rigidity_operator,
                collider_impulse=scratch.impulse_field.dof_values,
                has_colliders=self._mpm_model.collider.collider_mesh.shape[0] > 0,
                colored_cell_offsets=contact_cell_offsets,
                colored_cell_rows=contact_cell_rows,
                colored_velocity_nodes_per_cell=scratch.velocity_nodes_per_element,
                collider_environment_offsets=scratch.collider_environment_offsets,
            )

            # Retain graph to avoid immediate CPU sync
            solve_graph = solve_rheology(
                self.solver,
                self.max_iterations,
                self.tolerance,
                momentum_data,
                rheology_data,
                collision_data,
                scratch.delassus_scale,
                temporary_store=self.temporary_store,
                use_graph=self._use_cuda_graph,
                verbose=self.verbose,
                acceleration=self._rheology_acceleration,
            )

        for temporary in contact_temporaries:
            temporary.release()
        self._unapply_strain_basis_transform(scratch, basis_transform)

        return solve_graph

    def _update_particles(
        self,
        state_in: newton.State,
        state_out: newton.State,
        dt: float,
        pic: fem.PicQuadrature,
        scratch: ImplicitMPMScratchpad,
    ):
        """Update particle quantities (strains, velocities, ...) from grid fields an advect them."""

        model = self.model
        mpm_model = self._mpm_model

        advect_flags = (
            mpm_model.particle_flags if self._particle_activity is None else self._particle_activity.advect_flags
        )
        if state_out is not state_in and (
            self._particle_activity is not None or self._particle_working_set is not None
        ):
            state_out.mpm.particle_transform.assign(state_in.mpm.particle_transform)

        # Particle strains always evolve: the hardening law and the stress warm start read them,
        # and the material parameters that select them may change at runtime.
        with self._timer("Particle strain update"):
            # Update particle elastic strain from grid strain delta

            if state_in is state_out:
                elastic_strain_prev = wp.clone(state_in.mpm.particle_elastic_strain)
                particle_Jp_prev = wp.clone(state_in.mpm.particle_Jp)
            else:
                elastic_strain_prev = state_in.mpm.particle_elastic_strain
                particle_Jp_prev = state_in.mpm.particle_Jp

            # In place, the copy for skipped particles is a no-op, so no clone is needed for stress
            for previous, values in (
                (particle_Jp_prev, state_out.mpm.particle_Jp),
                (state_in.mpm.particle_stress, state_out.mpm.particle_stress),
                (elastic_strain_prev, state_out.mpm.particle_elastic_strain),
            ):
                wp.launch(
                    reset_particle_values,
                    dim=model.particle_count,
                    inputs=[
                        scratch.particle_cells,
                        mpm_model.material_particle_flags,
                        mpm_model.particle_density,
                        True,
                        previous,
                        values,
                    ],
                )

            fem.interpolate(
                update_particle_strains,
                at=pic,
                values={
                    "dt": dt,
                    "kinematic_elastic_strain": self.carry_residual_strain == "sampled",
                    "enable_compliance": mpm_model.enable_compliance,
                    "particle_flags": mpm_model.material_particle_flags,
                    "particle_density": mpm_model.particle_density,
                    "particle_volume": mpm_model.material_particle_volume,
                    "elastic_strain_prev": elastic_strain_prev,
                    "elastic_strain": state_out.mpm.particle_elastic_strain,
                    "particle_stress": state_out.mpm.particle_stress,
                    "particle_Jp_prev": particle_Jp_prev,
                    "particle_Jp": state_out.mpm.particle_Jp,
                    "material_parameters": mpm_model.material_parameters,
                },
                fields={
                    "grid_vel": scratch.velocity_field,
                    "plastic_strain_delta": scratch.plastic_strain_delta_field,
                    "elastic_strain_delta": scratch.elastic_strain_delta_field,
                    "stress": scratch.stress_field,
                },
                temporary_store=self.temporary_store,
            )

        # (A)PIC advection
        with self._timer("Advection"):
            for previous, values in (
                (state_in.particle_qd, state_out.particle_qd),
                (state_in.mpm.particle_qd_grad, state_out.mpm.particle_qd_grad),
            ):
                wp.launch(
                    reset_particle_values,
                    dim=model.particle_count,
                    inputs=[
                        scratch.particle_cells,
                        advect_flags,
                        mpm_model.particle_density,
                        False,
                        previous,
                        values,
                    ],
                )
            state_out.particle_q.assign(state_in.particle_q)

            fem.interpolate(
                advect_particles,
                at=pic,
                values={
                    "particle_flags": advect_flags,
                    "particle_volume": mpm_model.particle_volume,
                    "pos": state_out.particle_q,
                    "vel": state_out.particle_qd,
                    "vel_grad": state_out.mpm.particle_qd_grad,
                    "dt": dt,
                    "max_vel": model.particle_max_velocity,
                },
                fields={
                    "grid_vel": scratch.velocity_field,
                },
                temporary_store=self.temporary_store,
            )

    def _save_data(
        self,
        state_in: newton.State,
        scratch: ImplicitMPMScratchpad,
        last_step_data: LastStepData,
        state_out: newton.State,
    ):
        """Save data for next step or further processing."""

        # Copy current body_q to last_step_data.body_q_prev for next step's velocity computation
        last_step_data.save_collider_current_position(state_in.body_q)

        # Necessary fields for two-way coupling
        state_out.impulse_field = scratch.impulse_field
        state_out.collider_ids = scratch.collider_ids
        state_out.collider_position_field = scratch.collider_position_field
        state_out.collider_distance_field = scratch.collider_distance_field
        state_out.collider_normal_field = scratch.collider_normal_field

        # Necessary fields for grains rendering
        # Re-generated at each step, defined on space partition
        state_out.velocity_field = scratch.velocity_field

    def _require_velocity_space_fields(self, scratch: ImplicitMPMScratchpad, has_compliant_particles: bool):
        """Ensure velocity-space fields exist and match current spaces."""

        scratch.require_velocity_space_fields(has_compliant_particles)

    def _require_collision_space_fields(self, scratch: ImplicitMPMScratchpad, last_step_data: LastStepData):
        """Ensure collision-space fields exist and match current spaces."""
        scratch.require_collision_space_fields()
        last_step_data.require_collision_space_fields(
            scratch, particle_count=self._initial_particle_count if self._particle_working_set is not None else None
        )
        last_step_data.require_collider_previous_position(self._mpm_model.collider_body_q)

    def _require_strain_space_fields(self, scratch: ImplicitMPMScratchpad, last_step_data: LastStepData):
        """Ensure strain-space fields exist and match current spaces."""
        scratch.require_strain_space_fields(
            transform_basis=self.strain_basis[:3] != "pic"
            and self.strain_basis not in ("Q1", "S2")
            and scratch.strain_nodes_per_element > 1
        )
        last_step_data.require_strain_space_fields(
            scratch,
            smoothed=self._stress_warmstart == "smoothed",
            particle_count=self._initial_particle_count if self._particle_working_set is not None else None,
        )
        if (
            self.gimp
            and self._stress_warmstart
            and (
                self._stress_warmstart == "particles"
                or isinstance(scratch.stress_field.space.basis, fem.PointBasisSpace)
            )
        ):
            last_step_data.require_gimp_stress_fields(self.model.particle_count, self.model.device)

    def _load_warmstart(
        self,
        state_in: newton.State,
        last_step_data: LastStepData,
        scratch: ImplicitMPMScratchpad,
        pic: fem.PicQuadrature,
        inv_cell_volume: float,
    ):
        with self._timer("Warmstart fields"):
            self._warmstart_fields(last_step_data, scratch, pic)

            if (
                self.gimp
                and self._stress_warmstart
                and (
                    self._stress_warmstart == "particles"
                    or isinstance(scratch.stress_field.space.basis, fem.PointBasisSpace)
                )
            ):
                point_stress, point_valid, point_centers = last_step_data.gimp_stress
                fem.integrate(
                    integrate_gimp_point_stress,
                    quadrature=pic,
                    fields={"tau": scratch.sym_strain_test},
                    values={
                        "inv_cell_volume": inv_cell_volume,
                        "gimp_cells": scratch.particle_cells,
                        "point_stress": point_stress,
                        "point_valid": point_valid,
                        "point_centers": point_centers,
                        "voxel_size": self._mpm_model.voxel_size,
                        "particle_stress": state_in.mpm.particle_stress,
                        "particle_flags": self._mpm_model.material_particle_flags,
                    },
                    output=scratch.stress_field.dof_values,
                    temporary_store=self.temporary_store,
                )
                if self._stress_warmstart != "particles":
                    wp.launch(
                        inverse_scale_sym_tensor,
                        dim=scratch.strain_node_count,
                        inputs=[scratch.strain_node_particle_volume, scratch.stress_field.dof_values],
                    )
            elif self._stress_warmstart == "particles":
                fem.integrate(
                    integrate_particle_stress,
                    quadrature=pic,
                    fields={
                        "tau": scratch.sym_strain_test,
                    },
                    values={
                        "particle_stress": state_in.mpm.particle_stress,
                        "particle_flags": self._mpm_model.material_particle_flags,
                        "inv_cell_volume": inv_cell_volume,
                    },
                    output=scratch.stress_field.dof_values,
                )
            elif not self._stress_warmstart:
                scratch.stress_field.dof_values.zero_()

    def _warmstart_fields(
        self,
        last_step_data: LastStepData,
        scratch: ImplicitMPMScratchpad,
        pic: fem.PicQuadrature,
    ):
        """Interpolate previous grid fields into the current grid layout.

        Transfers impulse and stress fields from the previous grid to the new
        grid (handling nonconforming cases), and initializes the output state's
        grid fields to the current scratchpad fields.
        """

        prev_impulse_field = last_step_data.ws_impulse_field
        prev_stress_field = last_step_data.ws_stress_field

        domain = scratch.velocity_test.domain

        # The rebuildable sparse grid is refreshed in place, so the previous step's grid
        # topology no longer exists: a grid-to-grid (nonconforming) warmstart would read
        # stale cells. Skip those transfers (they only accelerate convergence); the
        # particle/point paths below still apply since they go through the PIC quadrature.
        grid_to_grid_warmstart = not self._sparse_rebuildable

        if isinstance(prev_impulse_field.space.basis, fem.PointBasisSpace):
            # point-based collisions, simply copy the previous impulses
            if scratch.contact_pic is not None:
                scratch.impulse_field.dof_values.zero_()
                wp.launch(
                    transfer_gimp_impulses,
                    dim=self.model.particle_count,
                    inputs=[
                        scratch.gimp_particle_contact_nodes,
                        prev_impulse_field.dof_values,
                        scratch.impulse_field.dof_values,
                        False,
                    ],
                )
            else:
                wp.launch(
                    gather_point_dof_values,
                    dim=scratch.impulse_field.space_partition.node_count(),
                    inputs=[
                        scratch.impulse_field.space_partition.space_node_indices(),
                        pic.cell_particle_indices,
                        prev_impulse_field.dof_values,
                        scratch.impulse_field.dof_values,
                    ],
                )
        elif grid_to_grid_warmstart:
            # Interpolate previous impulse
            prev_impulse_field = fem.NonconformingField(
                domain, prev_impulse_field, background=scratch.background_impulse_field
            )
            fem.interpolate(
                prev_impulse_field,
                dest=scratch.impulse_field,
                at=scratch.collider_fraction_test.space_restriction,
                reduction="first",
                temporary_store=self.temporary_store,
            )
        elif last_step_data.impulse_values is not None:
            # Collider nodes keep their positions across in-place rebuilds; match them by lattice key.
            wp.launch(
                load_values_by_lattice_key,
                dim=scratch.collider_node_count,
                inputs=[
                    scratch.collider_position_field.dof_values,
                    scratch.collider_environment_offsets,
                    2.0 / self._mpm_model.voxel_size,
                    last_step_data.impulse_keys,
                    last_step_data.impulse_values,
                    last_step_data.impulse_values.shape[0],
                    scratch.impulse_field.dof_values,
                ],
            )
        else:
            scratch.impulse_field.dof_values.zero_()

        # Interpolate previous stress
        if isinstance(prev_stress_field.space.basis, fem.PointBasisSpace):
            if self.gimp:
                # GIMP has unused subpoint slots with particle index -1. Its
                # point stresses are transferred through the per-overlap cache.
                scratch.stress_field.dof_values.zero_()
            else:
                wp.launch(
                    gather_point_dof_values,
                    dim=scratch.stress_field.space_partition.node_count(),
                    inputs=[
                        scratch.stress_field.space_partition.space_node_indices(),
                        pic.cell_particle_indices,
                        prev_stress_field.dof_values,
                        scratch.stress_field.dof_values,
                    ],
                )
        elif self._stress_warmstart in ("grid", "smoothed") and grid_to_grid_warmstart:
            prev_stress_field = fem.NonconformingField(
                domain, prev_stress_field, background=scratch.background_stress_field
            )
            fem.interpolate(
                prev_stress_field,
                dest=scratch.stress_field,
                at=scratch.sym_strain_test.space_restriction,
                reduction="first",
                temporary_store=self.temporary_store,
            )
        elif not self._sparse_rebuildable:
            pass
        else:
            # No grid-to-grid stress warmstart available for the rebuilt grid; start cold.
            scratch.stress_field.dof_values.zero_()

    def _save_keyed_impulses(self, scratch: ImplicitMPMScratchpad, last_step_data: LastStepData):
        """Save grid collider impulses sorted by lattice key; an in-place rebuild discards their node numbering."""
        node_count = scratch.collider_node_count
        last_step_data.require_keyed_impulses(node_count, self.model.device)
        wp.launch(
            compute_lattice_node_keys,
            dim=node_count,
            inputs=[
                scratch.collider_position_field.dof_values,
                scratch.collider_environment_offsets,
                2.0 / self._mpm_model.voxel_size,
            ],
            outputs=[last_step_data.impulse_keys, last_step_data.impulse_nodes],
        )
        wp.utils.radix_sort_pairs(last_step_data.impulse_keys, last_step_data.impulse_nodes, node_count)
        wp.launch(
            gather_sorted_node_values,
            dim=node_count,
            inputs=[last_step_data.impulse_nodes, scratch.impulse_field.dof_values],
            outputs=[last_step_data.impulse_values],
        )

    def _save_for_next_warmstart(
        self, scratch: ImplicitMPMScratchpad, pic: fem.PicQuadrature, last_step_data: LastStepData
    ):
        with self._timer("Save warmstart fields"):
            if (
                self.gimp
                and self._stress_warmstart
                and (
                    self._stress_warmstart == "particles"
                    or isinstance(scratch.stress_field.space.basis, fem.PointBasisSpace)
                )
            ):
                point_stress, point_valid, point_centers = last_step_data.gimp_stress
                point_valid.zero_()
                fem.interpolate(
                    gimp_store_point_stress,
                    at=pic,
                    fields={"stress": scratch.stress_field},
                    values={
                        "gimp_cells": scratch.particle_cells,
                        "point_stress": point_stress,
                        "point_valid": point_valid,
                        "point_centers": point_centers,
                        "particle_flags": self._mpm_model.material_particle_flags,
                    },
                    temporary_store=self.temporary_store,
                )
            last_step_data.rebind_collision_space_fields(scratch)

            if isinstance(last_step_data.ws_impulse_field.space.basis, fem.PointBasisSpace):
                # point-based collisions, simply copy the previous impulses
                if scratch.contact_pic is not None:
                    wp.launch(
                        transfer_gimp_impulses,
                        dim=self.model.particle_count,
                        inputs=[
                            scratch.gimp_particle_contact_nodes,
                            last_step_data.ws_impulse_field.dof_values,
                            scratch.impulse_field.dof_values,
                            True,
                        ],
                    )
                else:
                    wp.launch(
                        scatter_point_dof_values,
                        dim=scratch.impulse_field.space_partition.node_count(),
                        inputs=[
                            scratch.impulse_field.space_partition.space_node_indices(),
                            pic.cell_particle_indices,
                            scratch.impulse_field.dof_values,
                            last_step_data.ws_impulse_field.dof_values,
                        ],
                    )
            else:
                last_step_data.ws_impulse_field.dof_values.zero_()
                wp.launch(
                    scatter_field_dof_values,
                    dim=scratch.impulse_field.space_partition.node_count(),
                    inputs=[
                        scratch.impulse_field.space_partition.space_node_indices(),
                        scratch.impulse_field.dof_values,
                        last_step_data.ws_impulse_field.dof_values,
                    ],
                )
                if self._sparse_rebuildable:
                    self._save_keyed_impulses(scratch, last_step_data)

            last_step_data.rebind_strain_space_fields(scratch, smoothed=self._stress_warmstart == "smoothed")
            if isinstance(last_step_data.ws_stress_field.space.basis, fem.PointBasisSpace):
                if self.gimp:
                    # The per-overlap cache above replaces the particle-indexed
                    # scatter, which cannot represent multiple GIMP subpoints.
                    last_step_data.ws_stress_field.dof_values.zero_()
                else:
                    wp.launch(
                        scatter_point_dof_values,
                        dim=scratch.stress_field.space_partition.node_count(),
                        inputs=[
                            scratch.stress_field.space_partition.space_node_indices(),
                            pic.cell_particle_indices,
                            scratch.stress_field.dof_values,
                            last_step_data.ws_stress_field.dof_values,
                        ],
                    )
            else:
                last_step_data.ws_stress_field.dof_values.zero_()

                fem.interpolate(
                    scratch.stress_field,
                    dest=last_step_data.ws_stress_field,
                )

    def _max_colors(self):
        if not self.coloring:
            return 0
        return 27 if self.strain_basis == "Q1" else self._scratchpad.velocity_nodes_per_element

    def _compute_coloring(
        self,
        pic: fem.PicQuadrature,
        scratch: ImplicitMPMScratchpad,
    ):
        """Compute Gauss-Seidel coloring of strain nodes to avoid write conflicts.

        Writes scratch.color_offsets, scratch.color_indices.
        """

        space_partition = scratch._strain_space_restriction.space_partition
        grid = space_partition.geo_partition.geometry

        is_pic = self.strain_basis[:3] == "pic"

        if not is_pic:
            nodes_per_color_element = scratch.strain_nodes_per_element
            # Rebuildable sparse grids report capacity-sized node counts, so read
            # discontinuity from the basis name instead of comparing node counts.
            is_dg = _parse_grid_basis_name(self.strain_basis)[2]

        if is_pic or is_dg:
            # cell-based coloring

            # nodes in each element solved sequentially
            stencil_size = int(np.round(np.cbrt(scratch.velocity_nodes_per_element)))
            if isinstance(grid, fem.Nanogrid):
                voxels = grid._cell_ijk
                voxel_envs = grid.cell_env
                env_offsets = grid.env_offsets
                res = wp.vec3i(0)
            else:
                voxels = None
                voxel_envs = None
                env_offsets = None
                res = grid.res

            colored_element_count = space_partition.geo_partition.cell_count()
            partition_arg = space_partition.geo_partition.cell_arg_value(device=scratch.color_indices.device)

            colors = fem.borrow_temporary(self.temporary_store, shape=colored_element_count * 2 + 1, dtype=int)
            color_indices = scratch.color_indices.flatten()
            wp.launch(
                make_cell_color_kernel(space_partition.geo_partition),
                dim=colored_element_count,
                inputs=[
                    partition_arg,
                    stencil_size,
                    voxels,
                    voxel_envs,
                    env_offsets,
                    res,
                    colors,
                    color_indices,
                ],
            )

        elif self.strain_basis == "Q1":
            nodes_per_color_element = 1
            stencil_size = 3
            node_env_offsets = None
            env_offsets = None
            if isinstance(grid, fem.Nanogrid):
                voxels = grid._node_ijk
                node_env_offsets = getattr(space_partition, "env_offsets", None)
                env_offsets = grid.env_offsets
                res = wp.vec3i(0)
            else:
                voxels = None
                res = grid.res + wp.vec3i(1)

            colored_element_count = space_partition.node_count()
            space_node_indices = space_partition.space_node_indices()

            colors = fem.borrow_temporary(self.temporary_store, shape=colored_element_count * 2 + 1, dtype=int)
            color_indices = scratch.color_indices.flatten()
            wp.launch(
                node_color,
                dim=colored_element_count,
                inputs=[
                    space_node_indices,
                    stencil_size,
                    voxels,
                    node_env_offsets,
                    env_offsets,
                    res,
                    colors,
                    color_indices,
                ],
            )
        else:
            raise RuntimeError("Unsupported strain basis for coloring")

        wp.utils.radix_sort_pairs(
            keys=colors,
            values=color_indices,
            count=colored_element_count,
        )

        unique_colors = colors[colored_element_count:]
        color_count = unique_colors[colored_element_count:]
        color_node_counts = color_indices[colored_element_count:]

        wp.utils.runlength_encode(
            colors,
            value_count=colored_element_count,
            run_values=unique_colors,
            run_lengths=color_node_counts,
            run_count=color_count,
        )
        wp.launch(
            compute_color_offsets,
            dim=1,
            inputs=[self._max_colors(), color_count, unique_colors, color_node_counts, scratch.color_offsets],
        )

        # build color ranges from cell/node color indices
        if is_pic:
            wp.launch(
                make_dynamic_color_block_indices_kernel(
                    space_partition.geo_partition, space_partition, scratch.pic_domain_element_indices
                ),
                dim=colored_element_count,
                inputs=[
                    partition_arg,
                    space_partition.partition_arg_value(device=scratch.color_indices.device),
                    pic.cell_particle_offsets,
                    space_partition.space_topology.MAX_NODES_PER_ELEMENT,
                    scratch.color_indices,
                ],
            )
        elif is_dg:
            wp.launch(
                make_discontinuous_color_block_indices_kernel(space_partition.geo_partition, space_partition),
                dim=colored_element_count,
                inputs=[
                    partition_arg,
                    space_partition.partition_arg_value(device=scratch.color_indices.device),
                    nodes_per_color_element,
                    scratch.color_indices,
                ],
            )
        else:
            wp.launch(
                fill_uniform_color_block_indices,
                dim=colored_element_count,
                inputs=[nodes_per_color_element, scratch.color_indices],
            )

        colors.release()

    def _timer(self, name: str):
        return wp.ScopedTimer(
            name,
            active=self.enable_timers,
            use_nvtx=self._timers_use_nvtx,
            synchronize=not self._timers_use_nvtx,
        )


@wp.kernel(enable_backward=False)
def _sync_mpm_proxy_particle_points_kernel(
    collider_particle_offset: int,
    particle_q: wp.array[wp.vec3],
    collider_particle_ids: wp.array[int],
    collider_points: wp.array[wp.vec3],
):
    local_vertex = wp.tid()
    dst_particle = collider_particle_ids[collider_particle_offset + local_vertex]
    collider_points[local_vertex] = particle_q[dst_particle]


@wp.kernel(enable_backward=False)
def _sync_mpm_proxy_particle_velocities_kernel(
    collider_particle_offset: int,
    particle_qd: wp.array[wp.vec3],
    collider_particle_ids: wp.array[int],
    collider_velocities: wp.array[wp.vec3],
):
    local_vertex = wp.tid()
    dst_particle = collider_particle_ids[collider_particle_offset + local_vertex]
    collider_velocities[local_vertex] = particle_qd[dst_particle]


@wp.kernel(enable_backward=False)
def _rewind_mpm_proxy_particles_kernel(
    dt: float,
    particle_local_to_proxy_global: wp.array[int],
    proxy_flag: int,
    active_flag: int,
    particle_flags: wp.array[wp.int32],
    transfer_flags: wp.array[wp.int32],
    particle_gravity_acceleration: wp.array[wp.vec3],
    particle_f: wp.array[wp.vec3],
    coupling_forces: wp.array[wp.vec3],
    particle_inv_mass: wp.array[float],
    particle_qd: wp.array[wp.vec3],
):
    local_particle = wp.tid()
    proxy_global = particle_local_to_proxy_global[local_particle]
    if proxy_global < 0 or (particle_flags[local_particle] & proxy_flag) == 0:
        return

    # The source velocity already includes these forces. Gravity and particle_f are
    # applied by the solver on active particles only, and are removed likewise.
    force = coupling_forces[proxy_global]
    is_active = (transfer_flags[local_particle] & active_flag) != 0
    if particle_f and is_active:
        force += particle_f[local_particle]
    delta_v = dt * particle_inv_mass[local_particle] * force
    if is_active:
        delta_v = delta_v + dt * particle_gravity_acceleration[local_particle]

    particle_qd[local_particle] = particle_qd[local_particle] - delta_v


@wp.kernel(enable_backward=False)
def _harvest_mpm_proxy_particle_forces_kernel(
    dt: float,
    collider_ids: wp.array[int],
    collider_impulses: wp.array[wp.vec3],
    collider_impulse_pos: wp.array[wp.vec3],
    collider: Collider,
    particle_local_to_proxy_global: wp.array[int],
    proxy_flag: int,
    particle_flags: wp.array[wp.int32],
    out_particle_f: wp.array[wp.vec3],
):
    i = wp.tid()
    cid = collider_ids[i]

    if cid < 0 or cid + 1 >= collider.collider_particle_offsets.shape[0]:
        return

    vertex_offset = collider.collider_particle_offsets[cid]
    vertex_end = collider.collider_particle_offsets[cid + 1]
    if vertex_end <= vertex_offset:
        return

    mesh = collider.collider_mesh[cid]
    max_dist = collider_query_distance(collider, cid)
    query = wp.mesh_query_point_no_sign(mesh, collider_impulse_pos[i], max_dist)
    if not query.result:
        return

    indices = wp.mesh_get(mesh).indices
    tri = query.face
    local_i = indices[3 * tri + 0]
    local_j = indices[3 * tri + 1]
    local_k = indices[3 * tri + 2]

    dst_i = collider.collider_particle_ids[vertex_offset + local_i]
    dst_j = collider.collider_particle_ids[vertex_offset + local_j]
    dst_k = collider.collider_particle_ids[vertex_offset + local_k]

    f = collider_impulses[i] / dt
    w_i = query.u
    w_j = query.v
    w_k = 1.0 - w_i - w_j

    if dst_i >= 0 and dst_i < particle_local_to_proxy_global.shape[0]:
        proxy_global_i = particle_local_to_proxy_global[dst_i]
        if proxy_global_i >= 0 and (particle_flags[dst_i] & proxy_flag) != 0 and w_i > 0.0:
            wp.atomic_add(out_particle_f, proxy_global_i, w_i * f)
    if dst_j >= 0 and dst_j < particle_local_to_proxy_global.shape[0]:
        proxy_global_j = particle_local_to_proxy_global[dst_j]
        if proxy_global_j >= 0 and (particle_flags[dst_j] & proxy_flag) != 0 and w_j > 0.0:
            wp.atomic_add(out_particle_f, proxy_global_j, w_j * f)
    if dst_k >= 0 and dst_k < particle_local_to_proxy_global.shape[0]:
        proxy_global_k = particle_local_to_proxy_global[dst_k]
        if proxy_global_k >= 0 and (particle_flags[dst_k] & proxy_flag) != 0 and w_k > 0.0:
            wp.atomic_add(out_particle_f, proxy_global_k, w_k * f)


@wp.kernel(enable_backward=False)
def _clear_inactive_mpm_proxy_particle_forces_kernel(
    particle_local_to_proxy_global: wp.array[int],
    particle_flags: wp.array[wp.int32],
    proxy_flag: int,
    active_flag: int,
    out_particle_f: wp.array[wp.vec3],
):
    local_particle = wp.tid()
    proxy_global = particle_local_to_proxy_global[local_particle]
    if proxy_global < 0 or proxy_global >= out_particle_f.shape[0]:
        return
    particle_flag = particle_flags[local_particle]
    if (particle_flag & proxy_flag) != 0 and (particle_flag & active_flag) == 0:
        out_particle_f[proxy_global] = wp.vec3(0.0)


@wp.kernel(enable_backward=False)
def _rewind_mpm_proxy_bodies_kernel(
    dt: float,
    body_local_to_proxy_global: wp.array[int],
    coupling_forces: wp.array[wp.spatial_vector],
    proxy_flag: int,
    body_flags: wp.array[wp.int32],
    gravity: wp.array[wp.vec3],
    body_world: wp.array[wp.int32],
    collider_body_mass: wp.array[float],
    body_q: wp.array[wp.transform],
    body_inv_inertia: wp.array[wp.mat33],
    body_inv_mass: wp.array[float],
    body_qd: wp.array[wp.spatial_vector],
):
    local_body = wp.tid()
    proxy_global = body_local_to_proxy_global[local_body]
    # Rigid (zero-mass) colliders, such as kinematic proxies, keep their prescribed velocity.
    if proxy_global < 0 or _mpm_collider_body_mass(local_body, collider_body_mass) <= 0.0:
        return

    f = coupling_forces[proxy_global]
    g = _mpm_proxy_body_gravity(local_body, proxy_flag, body_flags, collider_body_mass, gravity, body_world)
    delta_v = dt * (body_inv_mass[local_body] * wp.spatial_top(f) + g)
    rot = wp.transform_get_rotation(body_q[local_body])
    delta_w = dt * wp.quat_rotate(
        rot,
        body_inv_inertia[local_body] * wp.quat_rotate_inv(rot, wp.spatial_bottom(f)),
    )

    body_qd[local_body] = body_qd[local_body] - wp.spatial_vector(delta_v, delta_w)


@wp.func
def _mpm_collider_body_mass(body: int, collider_body_mass: wp.array[float]):
    # Bodies missing from an external collider model act as rigid colliders.
    if body >= collider_body_mass.shape[0]:
        return 0.0
    return collider_body_mass[body]


@wp.func
def _mpm_proxy_body_gravity(
    body: int,
    proxy_flag: int,
    body_flags: wp.array[wp.int32],
    collider_body_mass: wp.array[float],
    gravity: wp.array[wp.vec3],
    body_world: wp.array[wp.int32],
):
    if (body_flags[body] & proxy_flag) == 0 or _mpm_collider_body_mass(body, collider_body_mass) <= 0.0:
        return wp.vec3(0.0)
    return gravity[body_world[body]]


@wp.kernel(enable_backward=False)
def _eval_mpm_proxy_body_gravity_kernel(
    proxy_flag: int,
    body_flags: wp.array[wp.int32],
    collider_body_mass: wp.array[float],
    gravity: wp.array[wp.vec3],
    body_world: wp.array[wp.int32],
    out_body_acceleration: wp.array[wp.vec3],
):
    body = wp.tid()
    out_body_acceleration[body] = _mpm_proxy_body_gravity(
        body, proxy_flag, body_flags, collider_body_mass, gravity, body_world
    )


@wp.kernel(enable_backward=False)
def _apply_mpm_proxy_body_gravity_kernel(
    dt: float,
    proxy_flag: int,
    body_flags: wp.array[wp.int32],
    collider_body_mass: wp.array[float],
    gravity: wp.array[wp.vec3],
    body_world: wp.array[wp.int32],
    body_qd_in: wp.array[wp.spatial_vector],
    body_qd_out: wp.array[wp.spatial_vector],
):
    body = wp.tid()
    g = _mpm_proxy_body_gravity(body, proxy_flag, body_flags, collider_body_mass, gravity, body_world)
    body_qd_out[body] = body_qd_in[body] + wp.spatial_vector(dt * g, wp.vec3(0.0))


@wp.kernel(enable_backward=False)
def _select_mpm_backward_collider_motion_kernel(
    proxy_flag: int,
    body_flags: wp.array[wp.int32],
    collider_body_mass: wp.array[float],
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    collider_body_qd: wp.array[wp.spatial_vector],
    out_body_qd: wp.array[wp.spatial_vector],
    out_body_q_prev: wp.array[wp.transform],
):
    body = wp.tid()
    if (body_flags[body] & proxy_flag) != 0 and _mpm_collider_body_mass(body, collider_body_mass) > 0.0:
        out_body_qd[body] = collider_body_qd[body]
        out_body_q_prev[body] = body_q[body]
    else:
        out_body_qd[body] = wp.spatial_vector()
        if body_q_prev and body < body_q_prev.shape[0]:
            out_body_q_prev[body] = body_q_prev[body]
        else:
            out_body_q_prev[body] = body_q[body]


@wp.kernel(enable_backward=False)
def _sum_mpm_proxy_body_impulses_kernel(
    impulse_scale: float,
    collider_ids: wp.array[int],
    collider_impulses: wp.array[wp.vec3],
    collider_impulse_pos: wp.array[wp.vec3],
    collider_body_ids: wp.array[int],
    proxy_flag: int,
    body_flags: wp.array[wp.int32],
    body_com: wp.array[wp.vec3],
    body_q: wp.array[wp.transform],
    body_impulse: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    cid = collider_ids[i]

    if cid < 0 or cid >= collider_body_ids.shape[0]:
        return

    body = collider_body_ids[cid]
    if body < 0 or body >= body_impulse.shape[0] or body >= body_com.shape[0] or (body_flags[body] & proxy_flag) == 0:
        return

    impulse = impulse_scale * collider_impulses[i]
    r = collider_impulse_pos[i] - wp.transform_point(body_q[body], body_com[body])
    wp.atomic_add(body_impulse, body, wp.spatial_vector(impulse, wp.cross(r, impulse)))


@wp.kernel(enable_backward=False)
def _apply_mpm_proxy_body_impulses_kernel(
    step_impulse: wp.array[wp.spatial_vector],
    proxy_flag: int,
    body_flags: wp.array[wp.int32],
    collider_body_mass: wp.array[float],
    collider_body_inv_inertia: wp.array[wp.mat33],
    body_q: wp.array[wp.transform],
    body_qd_in: wp.array[wp.spatial_vector],
    accumulated_impulse: wp.array[wp.spatial_vector],
    body_qd_out: wp.array[wp.spatial_vector],
):
    body = wp.tid()
    if (body_flags[body] & proxy_flag) == 0:
        return

    impulse = step_impulse[body]
    accumulated_impulse[body] = accumulated_impulse[body] + impulse

    qd = body_qd_in[body]
    mass = _mpm_collider_body_mass(body, collider_body_mass)
    if mass > 0.0:
        # Matches the collider compliance of the solve.
        rot = wp.transform_get_rotation(body_q[body])
        dw = wp.quat_rotate(rot, collider_body_inv_inertia[body] * wp.quat_rotate_inv(rot, wp.spatial_bottom(impulse)))
        qd = qd + wp.spatial_vector(wp.spatial_top(impulse) / mass, dw)
    body_qd_out[body] = qd


@wp.kernel(enable_backward=False)
def _harvest_mpm_proxy_wrenches_kernel(
    dt: float,
    body_local_to_proxy_global: wp.array[int],
    proxy_flag: int,
    body_flags: wp.array[wp.int32],
    collider_body_com: wp.array[wp.vec3],
    body_com: wp.array[wp.vec3],
    body_q: wp.array[wp.transform],
    body_impulse: wp.array[wp.spatial_vector],
    out_body_f: wp.array[wp.spatial_vector],
):
    body = wp.tid()
    proxy_global = body_local_to_proxy_global[body]
    if proxy_global < 0 or proxy_global >= out_body_f.shape[0] or (body_flags[body] & proxy_flag) == 0:
        return

    # Impulses are summed about the collider COM; body_f is referenced to the model COM.
    impulse = body_impulse[body]
    linear = wp.spatial_top(impulse)
    offset = wp.vec3(0.0)
    if body < collider_body_com.shape[0]:
        offset = wp.transform_vector(body_q[body], collider_body_com[body] - body_com[body])
    torque = wp.spatial_bottom(impulse) + wp.cross(offset, linear)
    wp.atomic_add(out_body_f, proxy_global, wp.spatial_vector(linear, torque) / dt)
    body_impulse[body] = wp.spatial_vector()
