# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import warnings
import weakref
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import warp as wp

from ...core._warnings import _external_warning_stacklevel
from ...core.host_transform import join_warp_values
from ...core.reset import mesh_reset_worlds
from ...core.types import override
from ...exceptions import NewtonDeprecationWarning
from ...geometry import ParticleFlags
from ...geometry.sdf_planar_recovery import MeshRecoveryData, empty_mesh_recovery
from ...geometry.soft_contacts_mesh import _make_soft_contact_filter_data
from ...geometry.tri_mesh_collision import (
    TriMeshCollisionDetector,
)
from ...sim import (
    BodyFlags,
    CollisionPipeline,
    Contacts,
    Control,
    JointType,
    Model,
    ModelBuilder,
    ModelFlags,
    State,
    StateFlags,
    TendonGuideFlags,
)
from ...sim.collide import _count_soft_particle_rigid_contact_pairs
from ...sim.custom_attributes import _warp_values_as_numpy
from ...sim.joint_mimic import has_supported_joint_mimics
from ...usd.utils import get_applied_api_schemas
from ...utils import is_graph_capture_allocation_enabled
from ...utils.mesh import build_vertex_adjacency_with_warp
from ..coupled.interface import CouplingInterface
from ..solver import SolverBase
from ..tendon_state import TendonStateMixin
from ..xpbd import kernels as xpbd_kernels
from ..xpbd.kernels import apply_joint_forces
from . import (
    contact_predictor,
    membrane_plasticity,
    particle_vbd_kernels,
    rigid_vbd_kernels,
    self_contact,
    vbd_coupling_kernels,
)
from .joint_mimic_kernels import (
    JointMimicData,
    accumulate_joint_mimics,
    seed_joint_mimic_rho,
    update_joint_mimic_duals,
)
from .particle_vbd_kernels import (
    NUM_THREADS_PER_COLLISION_PRIMITIVE,
    TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE,
    # Topological filtering helper functions
    accumulate_body_particle_attachment_force_and_hessian,
    accumulate_self_contact_force_and_hessian,
    accumulate_spring_force_and_hessian,
    # Planar DAT (Divide and Truncate) kernels
    apply_planar_truncation_parallel_by_collision,
    apply_truncation_ts,
    build_particle_body_contact_adjacency_active,
    # Solver kernels (particle VBD)
    forward_step,
    gather_particle_body_contact_force_and_hessian,
    make_solve_elasticity_tile,
    reset_particle_state,
    scatter_particle_body_contact_force_and_hessian,
    solve_elasticity,
    step_particle_body_attachment_lambda_rho,
    update_velocity,
    vbd_apply_particle_kinematic_targets,
)
from .rigid_vbd_kernels import (
    _NUM_CONTACT_THREADS_PER_BODY,
    CONTACT_HISTORY_NO_BUFFER,
    RigidContactHistory,
    RigidForceElementAdjacencyInfo,
    _count_body_particle_attachments_per_body,
    _fill_body_particle_attachments_per_body,
    accumulate_body_body_contacts_per_body,
    accumulate_body_particle_attachments_per_body,
    accumulate_body_particle_contacts_per_body,
    apply_body_truncation_ts,
    apply_rigid_soft_truncation,
    build_body_body_contact_lists,
    build_body_particle_contact_lists,
    check_contact_overflow,
    compute_body_body_contact_forces,
    compute_body_particle_contact_forces,
    compute_rigid_contact_forces,
    compute_rod_dahl_parameters,
    create_solve_rigid_body,
    create_update_duals_body_body_contacts,
    forward_step_rigid_bodies,
    init_body_body_contact_materials,
    init_body_body_contacts_alm,
    init_body_particle_contacts,
    init_rod_rest_bend_twist,
    refresh_body_structural_k,
    refresh_joint_material_params,
    reset_particle_body_attachment_state,
    reset_rigid_state,
    select_variant_bounding_radius,
    snapshot_body_body_contact_history,
    step_body_body_contact_C0_lambda,
    step_joint_C0_lambda_rho,
    update_body_velocity,
    update_duals_body_body_contacts,
    update_duals_joint,
    update_duals_particle_body_attachments,
    update_rod_dahl_state,
)
from .rod_relaxation_kernels import (
    prepare_rod_visco_step,
    relax_rod_visco_history,
    reset_rod_visco_history,
    update_rod_visco_history,
)
from .tendon_kernels import (
    TendonForceElementAdjacencyInfo,
    snapshot_tendon_segment_length_reference,
    update_tendon_segment_diagnostics,
)
from .vbd_coupling_kernels import (
    _harvest_vbd_body_particle_contact_forces_on_proxy_bodies_kernel,
    _harvest_vbd_proxy_particle_body_contact_forces_kernel,
    _harvest_vbd_proxy_particle_self_contact_forces_kernel,
    _harvest_vbd_proxy_wrenches_kernel,
    _update_vbd_body_input_state_kernel,
)

logger = logging.getLogger(__name__)

__all__ = ["SolverVBD"]


class _RigidCompliantAlmUnset:
    """Mark an omitted deprecated ``SolverVBD`` formulation argument."""

    def __repr__(self) -> str:
        return "_DEPRECATED_RIGID_COMPLIANT_ALM_UNSET"


_DEPRECATED_RIGID_COMPLIANT_ALM_UNSET: Any = _RigidCompliantAlmUnset()

_PARTICLE_CONTACT_GATHER_BLOCK_DIM = 128

# One component per branch, in the order used to pack the solver's material rows.
_ROD_MATERIAL_RELAXATION_FIELDS = {
    "rod_material_relaxation_time": "newton:vbd:rod:relaxationTime",
    "rod_material_bend_relaxation_ratio": "newton:vbd:rod:bendRelaxationRatio",
    "rod_material_twist_relaxation_ratio": "newton:vbd:rod:twistRelaxationRatio",
    "rod_material_stretch_relaxation_ratio": "newton:vbd:rod:stretchRelaxationRatio",
}


_ROD_HISTORY_NOT_RESERVED = (
    "Rod relaxation needs State history. Call SolverVBD.register_custom_attributes(builder) before finalizing "
    "with an active relaxation branch on a bound rod material."
)


def _ignore_imported_rod_history(_value, _context) -> None:
    """VBD initializes rod State history from its rest state or a user-supplied pose."""
    return None


class _RodRelaxationAttribute(ModelBuilder.CustomAttribute):
    """Marks the material and history attributes reserved for VBD rod relaxation."""


class _RodHistorySpec(Model.AttributeSpec):
    """Joint history allocated by VBD for an active material."""


def _rod_material_response_active(
    stiffness: np.ndarray,
    dofs: np.ndarray,
    mode: str,
    enabled: np.ndarray,
) -> bool:
    """Only zero stiffness disables an enabled axis. External integrators may distinguish bend X and Y."""
    selected = dofs[enabled]
    axes = {"stretch": (2,), "bend": (3, 4), "twist": (5,)}[mode]
    return any(np.any(stiffness[selected + axis] != 0.0) for axis in axes)


def _rod_relaxation_column(builder: ModelBuilder, name: str) -> np.ndarray:
    """Validate authored rows before narrowing them to float32."""
    attribute = builder.custom_attributes[f"vbd:{name}"]
    if not isinstance(attribute, _RodRelaxationAttribute):
        raise ValueError(f"Custom attribute '{attribute.key}' is reserved for VBD rod relaxation.")

    def checked(values):
        array = join_warp_values(values, wp.vec4)
        if array is None:
            # Warp 1.19 exposes half-precision vector buffers to NumPy as raw bits.
            array = np.asarray(_warp_values_as_numpy(values, (4,)))
        if array.shape != (len(values), 4):
            raise ValueError(f"{name} must contain four branch values per material.")
        if array.dtype.kind not in "iuf" or not np.all(
            np.isfinite(array) & (array >= 0.0) & (array <= np.finfo(np.float32).max)
        ):
            raise ValueError(f"{name} must contain finite, nonnegative float32 values.")
        packed = array.astype(np.float32, copy=False)
        if np.any((array > 0.0) & (packed == 0.0)):
            raise ValueError(f"{name} must not round a positive branch value to zero in float32.")
        return packed

    column = np.broadcast_to(checked([attribute.default]), (builder.rod_material_count, 4)).copy()
    rows = attribute.values
    if rows:
        column[list(rows)] = checked(list(rows.values()))
    return column


def _rod_relaxation_needs_history(builder: ModelBuilder) -> bool:
    """Only active branches on bound rods need per-joint State storage."""
    if not builder.rod_material_count:
        return False
    columns = {name: _rod_relaxation_column(builder, name) for name in _ROD_MATERIAL_RELAXATION_FIELDS}
    bindings = builder._joint_rod_bindings  # pyright: ignore[reportPrivateUsage]
    branches = columns["rod_material_relaxation_time"] > 0.0
    if not bindings or not np.any(branches):
        return False
    material_ids = np.fromiter(bindings.values(), dtype=np.intp, count=len(bindings))
    dofs = np.fromiter((builder.joint_qd_start[joint] for joint in bindings), dtype=np.intp, count=len(bindings))
    equilibrium = np.asarray(builder.joint_target_ke, dtype=np.float32)
    for mode in ("bend", "twist", "stretch"):
        ratio = columns[f"rod_material_{mode}_relaxation_ratio"]
        enabled = np.any(branches & (ratio > 0.0), axis=1)
        if _rod_material_response_active(equilibrium, dofs, mode, enabled[material_ids]):
            return True
    return False


def _read_rod_relaxation(value, context):
    """Import only authored float4 defaults on VBD curve materials."""
    from pxr import Gf, Sdf, Usd

    material = context["prim"]
    name = context["attr"].usd_attribute_name
    prop = material.GetAttribute(name)
    if value is None or prop.GetResolveInfo(Usd.TimeCode.Default()).GetSource() != Usd.ResolveInfoSourceDefault:
        return None
    apis = get_applied_api_schemas(material)
    if "NewtonVbdCurvesMaterialAPI" not in apis:
        return None
    if "PhysicsCurvesDeformableMaterialAPI" not in apis:
        logger.warning("%s: ignoring %s. Apply PhysicsCurvesDeformableMaterialAPI.", material.GetPath(), name)
        return None
    # GetTypeName() reports the schema type even when a weaker layer supplied a different type.
    authored_type = next(
        (spec.typeName for spec in prop.GetPropertyStack() if isinstance(spec.default, type(value))), None
    )
    if authored_type != Sdf.ValueTypeNames.Float4 or not isinstance(value, Gf.Vec4f):
        logger.warning(
            "%s: invalid %s (expected float4, got %s); treating it as unauthored.",
            material.GetPath(),
            name,
            authored_type,
        )
        return None
    if not all(0 <= x <= np.finfo(np.float32).max for x in value):
        logger.warning(
            "%s: invalid %s %s (expected four finite values >= 0); treating it as unauthored.",
            material.GetPath(),
            name,
            value,
        )
        return None
    return wp.vec4(*value)


def _finalize_rod_history(builder: ModelBuilder, model: Model, attribute: ModelBuilder.CustomAttribute) -> None:
    """Allocate both VBD State templates only for a bound rod with an active relaxation branch."""
    if attribute.name != "relaxation_history":
        return
    fields = (attribute, builder.custom_attributes["vbd:relaxation_twist_reference"])
    for spec in fields:
        # A merged builder can carry file-authored rows from before VBD registration.
        if spec.values:
            raise ValueError(
                f"Remove per-joint builder values for '{spec.key}'. Register VBD on the importing builder before "
                f"loading a file, or set model.vbd.{spec.name} after finalize() for an active relaxation material."
            )
    if not _rod_relaxation_needs_history(builder):
        return
    for spec in fields:
        if not isinstance(spec, _RodRelaxationAttribute):
            raise ValueError(f"Custom attribute '{spec.key}' is reserved for VBD rod history.")
        array = spec.build_array(model.joint_count, model.device, model.requires_grad)
        model.add_attribute(spec.name, array, spec.frequency, spec.assignment, spec.namespace)
        model._set_attribute_spec(spec.key, _RodHistorySpec(spec.frequency, spec.assignment, default=spec.default))


# ``NewtonVbdSceneAPI`` settings: constructor argument -> (dtype, default, USD attribute name).
# Read by both ``register_custom_attributes`` and ``SolverVBD.__init__``.
_SCENE_ATTRIBUTES = {
    "rigid_contact_history": (wp.bool, False, "newton:vbd:rigid:contactHistory"),
    "rigid_joint_linear_ke": (wp.float32, 1.0e5, "newton:vbd:rigid:jointLinearStiffness"),
    "rigid_joint_angular_ke": (wp.float32, 1.0e5, "newton:vbd:rigid:jointAngularStiffness"),
    "rigid_joint_linear_kd": (wp.float32, 0.0, "newton:vbd:rigid:jointLinearDamping"),
    "rigid_joint_angular_kd": (wp.float32, 0.0, "newton:vbd:rigid:jointAngularDamping"),
}


def _select_rigid_block_dim(launch_dim: int, device: wp.Device) -> int:
    """Expose more blocks on small rigid launches, allowing sub-warp blocks.

    Target as many blocks as SMs, with a four-thread minimum and a 256-thread
    maximum. This empirical tradeoff does not guarantee occupancy.
    """
    if not device.is_cuda:
        return 256

    target_blocks = device.sm_count
    block_dim = 4
    while block_dim < 256:
        candidate = 2 * block_dim
        if (launch_dim + candidate - 1) // candidate < target_blocks:
            break
        block_dim = candidate
    return block_dim


def _particle_contact_scatter_worker_count(soft_contact_max: int, particle_count: int, device) -> int:
    """Return the host-static worker grid for the per-record body-particle contact accumulation.

    Enough workers to fill the device (two 256-thread blocks per SM) or one per particle, whichever
    is larger, but never more than the contact capacity. Each worker strides over the active contact
    prefix, so the launch size is fixed for CUDA-graph capture while the work follows the active count.
    """
    sm_count = device.sm_count if device.is_cuda else 1
    return max(1, min(soft_contact_max, max(2 * 256 * sm_count, particle_count)))


def _is_tet_only_elasticity_model(model: Model) -> bool:
    """Return whether the model's active element materials are tetrahedral only."""
    if model.tet_count == 0:
        return False

    if model.tri_count > 0:
        tri_materials = model.tri_materials.numpy()
        if np.any((tri_materials[:, 0] > 0.0) | (tri_materials[:, 1] > 0.0)):
            return False

    if model.edge_count > 0:
        edge_bending_properties = model.edge_bending_properties.numpy()
        if np.any(edge_bending_properties[:, 0] > 0.0):
            return False

    return True


def _validate_compliant_alm_material_coefficient(
    values: Any,
    name: str,
    *,
    allow_negative: bool = False,
) -> None:
    """Require material coefficients representable by solver float storage."""
    values = np.asarray(values)
    if np.any(~np.isfinite(values)):
        raise ValueError(f"{name} must contain finite values")
    if not allow_negative and np.any(values < 0.0):
        raise ValueError(f"{name} must contain nonnegative values")
    if np.any(values > np.finfo(np.float32).max):
        raise ValueError(f"{name} must not exceed the float32 maximum")


class SolverVBD(TendonStateMixin, SolverBase, CouplingInterface):
    """An implicit VBD solver for particles and rigid bodies, with compliant ALM for rigid constraints.

    .. experimental::
        SolverVBD's public API and behavior may change without prior notice.

    Tuning guide: :ref:`Tuning VBD`
    (https://newton-physics.github.io/newton/stable/concepts/simulation_tuning_vbd.html)
    covers cloth, soft bodies, rigid bodies, cables, and their contacts:

    - Parameter effects: the constructor arguments that matter most for tuning,
      the model parameters, and the time step, substeps and iterations.
    - Contact handling: interaction distance, detection slack, query radius and motion
      budget; what DAT does to motion; how to set margin and gap.
    - A debug protocol: the jitter pipeline and the explosion checklist, each in order.
    - Special topics with symptom, cause and fix: the stiffness ratio (contact against
      elasticity, membrane against bending), a fine mesh converging slowly, DAT damping,
      bad assets, a smaller time step making things worse, self-contact tunneling.
    - Parameter combinations from the shipped examples, and rules of thumb.
    - Rigid bodies and cables: joint gains, cable materials, contact history and
      capacity, model updates, and reset.

    The math behind the advice (step objective, block solve, rigid bodies and joints, the
    energy terms, DAT) is on the solver page :doc:`/solvers/vbd`.

    This unified solver supports:
        - Particle simulation (cloth, soft bodies) using the VBD algorithm
        - Optional, state-local, perfectly plastic shell bending
        - Rigid body simulation (joints, contacts) using compliant ALM
        - Coupled particle-rigid body systems
        - Compliant and hard rigid-body-to-particle attachments

    Rigid bodies use compliant ALM: one finite-material formulation for
    structural joints, drives, limits, and body-body contacts. Authored finite
    stiffness controls physical compliance, while ``SolverVBD`` selects an
    internal ALM metric ``rho`` for numerical conditioning. For a material row,
    they combine as ``k_eff = k*rho/(k+rho)``, and a multiplier ``lambda`` carries
    accumulated reaction. Contact, structural-joint, drive, and limit coefficients
    must be finite and representable in float32.

    Joint limitations:
        - Supported joint types: BALL, FIXED, FREE, REVOLUTE, PRISMATIC, D6, ROD.
          DISTANCE joints are not supported.
        - :attr:`~newton.Model.joint_enabled` is supported for all joint types and
          is read live. After changing enable flags, call
          :meth:`notify_model_changed` with
          :attr:`~newton.ModelFlags.JOINT_PROPERTIES` to refresh derived contact
          conditioning and clear mimic history. Structural-slot material (``rigid_joint_linear_ke``/
          ``rigid_joint_angular_ke``), constraint layout, and non-ROD drive/limit
          rest-angle offsets are captured at construction; rebuild ``SolverVBD``
          after changing them.
        - :attr:`~newton.Model.joint_target_ke`/:attr:`~newton.Model.joint_target_kd` are supported
          for REVOLUTE, PRISMATIC, D6 (as drives), and ROD (as stretch, shear,
          bend, and twist stiffness and damping).
          VBD interprets ``kd`` as absolute damping in physical units. ROD values are cached in
          solver-owned buffers at construction; after editing them call
          :meth:`notify_model_changed` with
          :attr:`~newton.ModelFlags.JOINT_DOF_PROPERTIES` to refresh that cache. REVOLUTE,
          PRISMATIC, and D6 drive/limit coefficients are gathered live from the model on every
          solve and need no notification.
        - :attr:`~newton.Model.joint_limit_lower`/:attr:`~newton.Model.joint_limit_upper` and
          :attr:`~newton.Model.joint_limit_ke`/:attr:`~newton.Model.joint_limit_kd` are supported
          for REVOLUTE, PRISMATIC, and D6 joints.
        - Angular winding is retained for REVOLUTE joints and D6 joints with
          exactly one angular DOF. Tracking requires less than ``pi`` radians
          of relative rotation per solver step, including prediction and
          solver corrections. The first step after construction or
          :meth:`reset` starts from the pose-equivalent angle nearest the rest
          coordinate (the joint's :attr:`~newton.Model.joint_q` value at
          solver construction). If the joint's limits span less than a full
          turn (beyond float32 rounding) and :attr:`~newton.Model.joint_limit_ke` is positive, it starts
          from the equivalent with the least limit violation instead (counting
          up to 0.1 rad past a bound as resting on that bound, and breaking
          ties toward the rest coordinate).
        - :attr:`~newton.Control.joint_f` (feedforward forces) is supported,
          including six-component world-frame wrenches for ROD joints.
        - Not supported: :attr:`~newton.Model.joint_armature`, :attr:`~newton.Model.joint_friction`,
          :attr:`~newton.Model.joint_effort_limit`, :attr:`~newton.Model.joint_velocity_limit`,
          :attr:`~newton.Model.joint_target_mode`, and equality constraints.
        - Joint-owned mimic relationships are supported for PRISMATIC, REVOLUTE, and D6 joints.
          They contribute implicit finite-stiffness rows to the body solve, using
          ``rigid_joint_linear_ke`` or ``rigid_joint_angular_ke`` for each follower coordinate.
          Rows whose follower or reference coordinate is within about 6 degrees of a multi-axis D6
          gimbal lock are softened to stay finite, including linear followers of angular references.
          After changing mimic properties, call :meth:`notify_model_changed` with
          :attr:`~newton.ModelFlags.JOINT_PROPERTIES` to clear mimic history.
          If the solver was constructed without supported mimics, rebuild it after adding the first one.

        See :ref:`Joint feature support` for the full comparison across solvers.

    Tendon limitations:
        - Static routes and isolated dynamic ROLLER guides are supported.
          Every tendon segment has a minimum effective compliance of ``1.0e-8`` m/N.
        - Call :meth:`newton.ModelBuilder.color` after adding tendons so that
          segment endpoints receive different rigid-body colors.

    Particle-body attachment limitations:
        - Attachments are translational and constrain one particle to a body-local point.
        - Attachments are compliant-ALM rows with a limit-row penalty: a finite
          ``stiffness`` keeps its physical spring offset under load, while infinite
          stiffness is the hard limit of the same row and ignores ``damping``.
          Multipliers are retained across steps, scaled by 0.999 per step by default. Finite
          iterations can leave residual error, especially for conflicting constraints.
        - Both endpoints must be integrated by this solver. Attachments are not supported
          with ``integrate_with_external_rigid_solver=True``.

        See :ref:`Particle-body attachments` for authoring and cross-solver behavior.

    Buffer sizing:
        Body-body contact state is pre-allocated from ``model.rigid_contact_max`` when a
        :class:`~newton.CollisionPipeline` has already published it and this solver owns the
        rigid system. Body-particle contact state is pre-sized from a world-aware
        particle-shape pair count, which excludes the
        ``enable_rigid_soft_full_surface_contact`` edge/face headroom. Both grow from
        ``Contacts`` on the first :meth:`step`, and the rigid contact force outputs grow in
        :meth:`collect_rigid_contact_forces`. During graph capture,
        ordinary lazy resizing is supported on CPU and on CUDA with Warp's
        stream-ordered memory pool enabled; otherwise the solver raises with
        guidance to pre-size before capture. Rigid contact history is
        cross-replay-persistent state, so it must always be allocated before
        capture regardless of the device's allocation-during-capture support --
        allocating it inside a graph records a `wp.zeros` fill that wipes the
        warm-start buffers on every replay. With ``rigid_contact_history=True``,
        construct :class:`~newton.CollisionPipeline` before ``SolverVBD``, or run
        one uncaptured solver step before capture.

    Contact force observables:
        Request :attr:`~newton.solvers.SolverBase.ObservableKind.CONTACT_F` with :meth:`observables`
        and pass the container to :meth:`step` to evaluate one wrench per body-body contact
        (when this solver integrates the rigid bodies) and per rigid-soft contact record --
        particle, edge, and face -- at the final configuration. The step writes directly into
        :attr:`~newton.solvers.SolverBase.Observables.contact_f` without changing the simulation result.
        Unused rows, including rigid rows owned by an external rigid solver, are zero.
        Soft self-contact forces are not reported. See :ref:`vbd_contact_forces` for the wrench
        convention and a usage guide.

    References:
        - Anka He Chen, Ziheng Liu, Yin Yang, and Cem Yuksel. 2024. Vertex Block Descent. ACM Trans. Graph. 43, 4, Article 116 (July 2024), 16 pages.
          https://doi.org/10.1145/3658179
        - Anka H. Chen, Jerry Hsu, Youssef Ayman, and Miles Macklin. 2026. Divide and Truncate: A Penetration and Inversion Free Framework for Coupled Multi-physics System. In ACM SIGGRAPH 2026 Conference Papers.
          https://doi.org/10.1145/3799902.3811143
        - Anka He Chen, Jerry Hsu, Ziheng Liu, Miles Macklin, Yin Yang, and Cem Yuksel. 2025. Offset Geometric Contact. ACM Trans. Graph. 44, 4.
          https://doi.org/10.1145/3731205

    Note:
        `SolverVBD` requires coloring for each system it solves:

        - Particle coloring: :attr:`newton.Model.particle_color_groups` (required if particles are present)
        - Rigid body coloring: :attr:`newton.Model.body_color_groups` (required if rigid bodies are integrated by VBD)

        Call :meth:`newton.ModelBuilder.color` to automatically color both particles and rigid bodies.

        For non-ROD rigid joints, VBD uses ``model.body_q`` as the structural
        rest pose and reads ``model.joint_q`` for drive/limit rest-angle
        offsets. The body transforms must match the joint angles at solver
        creation time (see example below).

        For ROD joints, SolverVBD captures structural-rest bend and twist from
        ``model.joint_rest_q`` when constructed. After changing these Model-owned
        rest rotations, call :meth:`notify_model_changed` with
        :attr:`~newton.ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES`; the broader
        :attr:`~newton.ModelFlags.JOINT_DOF_PROPERTIES` also refreshes it.

        For CUDA graph capture, the recommended construction order is
        ``CollisionPipeline`` -> ``Contacts`` -> ``SolverVBD``, all before capture.

    Example
    -------

    .. code-block:: python

        # Automatically color both particles and rigid bodies
        builder.color()

        model = builder.finalize()

        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()

        solver = newton.solvers.SolverVBD(model)

        # Initialize states and control
        state_in = model.state()
        state_out = model.state()
        control = model.control()

        # Simulation loop
        for i in range(100):
            collision_pipeline.collide(state_in, contacts)
            solver.step(state_in, state_out, control, contacts, dt)
            state_in, state_out = state_out, state_in
    """

    supports_collision_pipeline = True

    class ObservableKind(SolverBase.ObservableKind):
        """Standard and VBD-specific observable kinds.

        See :ref:`solver_observables` for solver-specific kinds.

        .. experimental::
        """

        SOLVER_RESIDUAL_HISTORY = "solver_residual_history"
        """Per-iteration, per-world convergence residuals of the latest step; see :ref:`vbd_residual_history`."""

    @dataclass(eq=False)
    class Observables(SolverBase.Observables):
        """Standard and VBD-specific observable arrays.

        .. experimental::
            The solver observable API may change without prior notice.
        """

        solver_residual_history: wp.array2d[wp.float32] | None = SolverBase.Observables.field(  # noqa: RUF009
            dtype=wp.float32, frequency=Model.AttributeFrequency.WORLD
        )
        """Per-iteration :attr:`~newton.solvers.SolverBase.Observables.solver_residual` [J], shape
        ``(iterations, world_count + 1)``; see :ref:`vbd_residual_history`."""

    SUPPORTED_OBSERVABLES = frozenset(
        {
            SolverBase.ObservableKind.CONTACT_F,
            SolverBase.ObservableKind.SOLVER_RESIDUAL,
            ObservableKind.SOLVER_RESIDUAL_HISTORY,
            *TendonStateMixin._TENDON_OBSERVABLES,
        }
    )

    @property
    def _solves_tendon_material(self) -> bool:
        return self.iterations > 0 and not self.integrate_with_external_rigid_solver

    @property
    @override
    def supported_observables(self) -> frozenset[str]:
        if not self._solves_tendon_material:
            return self.SUPPORTED_OBSERVABLES - self._TENDON_OBSERVABLES
        return self.SUPPORTED_OBSERVABLES

    def __init__(
        self,
        model: Model,
        *,
        # Common parameters
        iterations: int | None = None,
        friction_epsilon: float = 1e-2,
        dat_conservative_bound_relaxation: float = 0.85,
        integrate_with_external_rigid_solver: bool = False,
        # Particle parameters
        particle_contact_initialization: bool = False,
        particle_enable_self_contact: bool = False,
        particle_self_contact_margin: float | None = None,
        particle_self_contact_gap: float | None = None,
        particle_vertex_contact_buffer_size: int = 32,
        particle_edge_contact_buffer_size: int = 64,
        particle_edge_parallel_epsilon: float = 0.0,
        particle_enable_tile_solve: bool = True,
        particle_topological_contact_filter_threshold: int = 2,
        particle_rest_shape_contact_exclusion_radius: float = 0.0,
        particle_external_vertex_contact_filtering_map: dict | None = None,
        particle_external_edge_contact_filtering_map: dict | None = None,
        # Rigid body - constraint formulation and stabilization
        rigid_compliant_alm: bool = _DEPRECATED_RIGID_COMPLIANT_ALM_UNSET,
        rigid_avbd_alpha: float | None = None,  # Shared alpha override; None uses zero
        rigid_avbd_joint_alpha: float | None = None,  # Joint alpha override
        rigid_avbd_contact_alpha: float | None = None,  # Body-body contact alpha override
        rigid_avbd_gamma: float | None = None,  # Per-step decay for persisted lambda; None uses 0.999
        # Rigid body - contacts
        rigid_contact_history: bool | None = None,  # Body-body contact numeric warm-start
        rigid_body_contact_buffer_size: int = 64,  # Per-body body-body contact list capacity
        rigid_body_particle_contact_buffer_size: int = 256,  # Per-body soft-contact list capacity (particle + edge/face)
        rigid_soft_contact_use_log_barrier: bool = False,  # Use particle-style normal log barrier
        # Rigid body - joints
        rigid_joint_linear_ke: float | None = None,  # Structural linear joint stiffness
        rigid_joint_angular_ke: float | None = None,  # Structural angular joint stiffness
        rigid_joint_linear_kd: float | None = None,  # Absolute damping for non-rod linear joint constraints
        rigid_joint_angular_kd: float | None = None,  # Absolute damping for non-rod angular joint constraints
        # Tendons
        tendon_max_sweeps: int | None = None,
        tendon_settle_tol: float = 1.0e-3,
        tendon_settle_atol: float = 1.0e-6,
        tendon_activation_tol: float = 2.0e-3,
        tendon_material_direct: bool = False,
        # Rigid body - penetration-free DAT truncation
        rigid_soft_enable_dat: bool = False,  # Truncate rigid pose updates against per-contact division planes
        rigid_soft_dat_use_interval_arithmetic: bool = False,  # Experimental interval verification of rigid trajectories
        deterministic: wp.DeterministicMode | None = None,
        enable_fast_math: bool = True,
        collision_pipeline: CollisionPipeline | None = None,
        collision_frequency: Mapping[SolverBase.CollisionSlot, int] | None = None,
        collision_frequency_type: Mapping[SolverBase.CollisionSlot, SolverBase.CollisionFrequencyType] | None = None,
    ):
        """
        Args:
            model: The `Model` object used to initialize the integrator. Must be identical to the `Model` object passed
                to the `step` function.

            iterations: Number of VBD iterations per step. If ``None``, use the registered
                ``newton:maxSolverIterations`` scene value, or ``10`` if absent or ``-1``.
                Explicit values override the scene.
            friction_epsilon: Small sliding-speed threshold [m/s]. Regularizes
                particle and rigid-soft friction.
                Does not affect compliant-ALM rigid-rigid contacts.
            dat_conservative_bound_relaxation: Relaxation factor in (0, 1) shared by every Divide-and-Truncate
                (DAT) truncation: soft self-contact (``particle_enable_self_contact``) and rigid-soft
                (``rigid_soft_enable_dat``). It scales every truncation scalar, and each side's motion
                budget between detections is 0.5 x relaxation x the detection query radius.
            integrate_with_external_rigid_solver: Indicator for coupled rigid body-cloth simulation. When set to `True`,
                the solver assumes rigid bodies are integrated by an external solver (one-way coupling).

            particle_contact_initialization: Start the particle iterations with a contact-only
                prediction from the current gaps, masses, stiffnesses and friction. Supports particle
                self-contact and contacts with static, kinematic or externally integrated shapes.
                At rigid supports the predictor can stop approach and leaves rebound to the full solve.
                With few iterations a load transmitted through cloth can still cause excess slip,
                and cloth can stay on an opening gripper longer than in a converged solve.
                Adds four Jacobi sweeps (32 with self-contact) and 80 bytes of scratch space per
                self-contact candidate slot and soft-contact slot.
                After enabling this option at runtime or increasing contact capacity, run an
                uncaptured step with the intended contact buffers before capturing a CUDA graph.
                The inertial target is unchanged. Zero iterations always use the inertial start.
            particle_enable_self_contact: Whether to enable self-contact detection for particles.
                Requires an active soft self-contact collision schedule: ``CollisionFrequencyType.NONE``
                for the ``SOFT_SELF_CONTACT`` slot raises at :meth:`step`, because the self-contact
                trajectory reference is refreshed only when detection runs.
            particle_self_contact_margin: Self-contact interaction distance [m] — the surface offset at
                which vertex-triangle and edge-edge pairs start to interact. Defaults to 0.2.
            particle_self_contact_gap: Additional detection-only distance [m]; self-contact detection
                queries use ``margin + gap``, mirroring the ``ShapeConfig.margin`` / ``gap`` convention.
                Defaults to 0. Give it ~0.5-1x the margin of slack to avoid missing contacts.
            particle_vertex_contact_buffer_size: Preallocation size for each vertex's vertex-triangle collision
                buffer. Pairs beyond this capacity are silently dropped during detection.
            particle_edge_contact_buffer_size: Preallocation size for each edge's edge-edge collision buffer. Pairs
                beyond this capacity are silently dropped during detection.
            particle_edge_parallel_epsilon: Squared length threshold [m²] for treating an edge as a point.
                The default collapses only zero-length edges. Warp handles parallel edges separately.
                With an owned collision pipeline, positive values also set the sine threshold for
                rigid-soft mesh edge reference normals. Zero keeps the angular threshold at ``1e-5``.
            particle_enable_tile_solve: Whether to accelerate the particle solver using tile API.
                The tiled kernel is specialized once at construction from the model's element
                materials (e.g. a tetrahedra-only model compiles without triangle/edge code paths);
                rebuild the solver after changing triangle or edge stiffness.
            particle_topological_contact_filter_threshold: Maximum topological distance (measured in rings) under which candidate
                self-contacts are discarded. Set to a higher value to tolerate contacts between more closely connected mesh
                elements. Only used when `particle_enable_self_contact` is `True`. Note that setting this to a value larger than 3 will
                result in a significant increase in computation time.
            particle_rest_shape_contact_exclusion_radius: Additional world-space distance threshold for filtering topologically close
                primitives. Candidate contacts with a rest separation shorter than this value are ignored. The distance is
                evaluated in the rest configuration conveyed by `model.particle_q`. Only used when `particle_enable_self_contact` is `True`.
            particle_external_vertex_contact_filtering_map: Optional dictionary used to exclude additional vertex-triangle pairs during
                contact generation. Keys must be vertex primitive ids (integers), and each value must be a `list` or
                `set` containing the triangle primitives to be filtered out. Only used when `particle_enable_self_contact` is `True`.
            particle_external_edge_contact_filtering_map: Optional dictionary used to exclude additional edge-edge pairs during contact
                generation. Keys must be edge primitive ids (integers), and each value must be a `list` or `set`
                containing the edges to be filtered out. Only used when `particle_enable_self_contact` is `True`.

            rigid_compliant_alm: Deprecated; omit it. Compliant ALM is always used for
                body-body contacts, structural joints, drives, and limits. Explicit
                ``True`` is accepted with a
                :class:`~newton.NewtonDeprecationWarning`; ``False``, the
                removed legacy AVBD path, raises :class:`ValueError`, and
                ``None`` raises :class:`TypeError`.

                .. deprecated:: 1.9
            rigid_avbd_alpha: Deprecated; omit it. C0 stabilization strength (``C_stab = C - alpha * C0``).
                Range: [0, 1]. Controls both joints and body-body contacts when neither class-specific
                override (``rigid_avbd_joint_alpha`` / ``rigid_avbd_contact_alpha``) is set.
                ``None`` uses ``0.0`` for both constraint classes (the raw material residual).
                An explicit value is still applied and emits a :class:`~newton.NewtonDeprecationWarning`.

                .. deprecated:: 1.9
            rigid_avbd_joint_alpha: Deprecated; omit it. Joint-specific alpha override. ``None`` falls back to
                ``rigid_avbd_alpha`` when set, otherwise to ``0.0``.
                An explicit value is still applied and emits a :class:`~newton.NewtonDeprecationWarning`.

                .. deprecated:: 1.9
            rigid_avbd_contact_alpha: Deprecated; omit it. Body-body contact alpha override. ``None`` falls back
                to ``rigid_avbd_alpha`` when set, otherwise ``0.0`` (authored
                contact stiffness applies to the raw residual).
                Alpha is stabilization only; retention is set separately by
                ``rigid_avbd_gamma``.
                An explicit value is still applied and emits a :class:`~newton.NewtonDeprecationWarning`.

                .. deprecated:: 1.9
            rigid_avbd_gamma: Deprecated; omit it. Per-step retention factor for persisted lambda in joints,
                particle-body attachments, and validated contacts. Lower values discard history faster.
                ``None`` uses ``0.999``.
                An explicit value is still applied and emits a :class:`~newton.NewtonDeprecationWarning`.

                .. deprecated:: 1.9
            rigid_contact_history: Whether to persist body-body numeric contact state
                across steps using ``Contacts.rigid_contact_match_index``. Matched rows
                restore their normal multiplier. With latest
                matching it also restores projected tangential multipliers as a
                numerical warm start; with sticky matching, tangential memory is
                represented by the collision pipeline's replayed material anchor.
                Matched contacts also restore projected angular-friction multipliers.
                History is restored only from the contact set
                the previous step solved: a step on the same contacts (no collision
                pass in between) restores each contact from itself, and the match
                indices are used only when
                ``Contacts.rigid_contact_match_generation`` reports that they refer
                to that set. Contacts start cold after a collision pass into another
                buffer, two passes between steps, or with another buffer. Contact
                geometry remains owned by the collision pipeline. Requires ``CollisionPipeline(contact_matching="latest")`` or ``"sticky"``.
                Ignored when ``integrate_with_external_rigid_solver=True`` or
                ``model.body_count == 0``. During graph capture, construct the
                collision pipeline before ``SolverVBD`` so history is pre-allocated,
                or run one uncaptured solver step before capture.
                ``None`` (default) reads ``model.vbd.rigid_contact_history`` when
                registered, otherwise uses ``False``.
            rigid_body_contact_buffer_size: Max body-body contacts per rigid body for per-body contact lists.
            rigid_body_particle_contact_buffer_size: Capacity of the per-body soft-contact adjacency
                list, including currently ineligible mesh candidates. If a body's list overflows, force
                evaluation and coupling feedback scan all stored soft contacts for that body instead.
                This preserves reactions but can increase evaluation cost.
            rigid_soft_contact_use_log_barrier: Whether body-particle normal contacts use the same C2
                log-barrier law as particle self-contact. When ``False`` (default), they use the quadratic
                penalty law.
            rigid_joint_linear_ke: Material stiffness for non-rod structural linear joint slots and linear mimic
                coordinates [N/m].
                ``None`` (default) reads ``model.vbd.rigid_joint_linear_ke`` when
                registered, otherwise uses ``1.0e5``. A scene-authored value must be finite and
                non-negative.
            rigid_joint_angular_ke: Material stiffness for non-rod structural angular joint slots and angular mimic
                coordinates [N·m/rad].
                ``None`` (default) reads ``model.vbd.rigid_joint_angular_ke`` when
                registered, otherwise uses ``1.0e5``. A scene-authored value must be finite and
                non-negative.
            rigid_joint_linear_kd: Damping coefficient for non-rod linear joint constraints [N·s/m].
                ``None`` (default) reads ``model.vbd.rigid_joint_linear_kd`` when
                registered, otherwise uses ``0.0``. Negative explicit values are clamped to 0; a
                scene-authored value must be finite and non-negative.
            rigid_joint_angular_kd: Damping coefficient for non-rod angular joint constraints [N·m·s/rad].
                ``None`` (default) reads ``model.vbd.rigid_joint_angular_kd`` when
                registered, otherwise uses ``0.0``. Negative explicit values are clamped to 0; a
                scene-authored value must be finite and non-negative.
            rigid_soft_enable_dat: Whether to apply Divide-and-Truncate (DAT) penetration-free
                truncation to rigid-soft contacts, symmetric to particle self-contact truncation.
                Each rigid-soft contact reported by the owned collision pipeline defines a division
                plane at its detection-time reference configuration; rigid pose updates and particle
                displacements are jointly truncated so neither side crosses it. Rigid rotation makes
                trajectories curved, so crossing times are found by sampling and bisection,
                optionally certified with interval arithmetic. Full-surface mesh contacts use
                complete VT/TV/EE primitives through Contacts.soft_contact_rigid_indices;
                every corner stays on its assigned side of a certified separating plane.
                Requires a solver-owned pipeline (``collision_pipeline=``); each side's motion budget
                between detections is 0.5 x ``dat_conservative_bound_relaxation`` x the minimum
                rigid-soft query radius,
                where a query radius is the pipeline gap plus the soft feature radius and rigid
                shape margin. With
                ``collision_frequency_type`` AUTO, the rigid slot resolves to ``PRE_POST_INIT``
                (detect before and right after initialization), matching the self-contact slot;
                raise the detection frequency (``ITERATIONS``) to widen the per-step motion budget
                for fast bodies. Kinematic bodies move outside the solver and are not truncated.
                The motion budget is fixed at construction from the pipeline's
                ``soft_contact_gap`` and the model's particle radii and shape margins; later
                changes to those values are not reflected. While enabled, the isotropic budget
                bounds the per-detection motion of every dynamic body and particle in the
                model, not only those near soft geometry.

                Full-surface mesh coverage includes every mesh edge and nearby VT/TV/EE pair,
                including rows ineligible for contact forces. It requires initially separated
                geometry; topology, nonzero mesh scales, radii, and motion bounds must remain unchanged. Analytic
                and penetration-recovery contacts retain their point-anchor behavior; this
                is not a general initial-penetration recovery method. When no separating
                plane can be certified, the affected primitives freeze. Contact overflow
                makes DAT coverage incomplete; stop the simulation and increase contact
                capacity if an overflow is reported.
                Sampling and bisection alone can miss a rigid trajectory that crosses and
                returns between samples; enable the experimental interval path to certify
                the complete rigid trajectory.
            rigid_soft_dat_use_interval_arithmetic: Selector for rigid DAT trajectory
                truncation. ``False`` uses sampling and bisection, plus an interval
                derivative bound that releases rows starting inside the empty band only
                when their signed distance is certified nonincreasing; ``True``
                additionally certifies the whole sampled prefix with interval arithmetic
                to detect crossings between sample points. Only used when
                ``rigid_soft_enable_dat`` is ``True``.

                .. experimental::
                    The Stage-2 prefix certification is experimental and may change or be
                    removed; the derivative bound is part of the default path.
            deterministic: Opt-in determinism for this solver's atomic-emitting
                kernel modules. Pass a :class:`warp.DeterministicMode`, or
                ``None`` (default) to inherit the current
                ``wp.config.deterministic`` mode. Body-particle contact forces
                are accumulated per contact record with atomics in
                ``NOT_GUARANTEED`` mode and gathered per particle without
                atomics in every other mode.
            enable_fast_math: Compile the particle kernels, the rigid body
                solve, and the joint dual update with Warp's ``fast_math``
                (approximate division and square root). Results change at the
                floating-point rounding level. Ignored on CPU.
            tendon_max_sweeps: Maximum capstan material sweeps per solve. By default, up to 256,
                or eight for provisional elastic-wrap solves with early-out. An explicit limit applies at every pose.
            tendon_settle_tol: Relative projected capstan-force residual tolerance [dimensionless].
                Checked before float32 rest-length writeback; on stiff segments, stored forces can miss this tolerance.
                Zero disables early-out; must be finite and nonnegative.
            tendon_settle_atol: Absolute projected capstan-force residual tolerance [N].
                Combined with the relative tolerance; must be finite and nonnegative.
            tendon_activation_tol: Relative radius gap that inactive dynamic rollers must cross before activation.
            tendon_material_direct: Solve material transfer jointly across each anchor-to-anchor route.

                .. experimental::
                    The direct material solver option may change.

                Inextensible tendons and rigid-wrap routes with more than 32 segments between anchors use sweeps.
                Elastic wraps use an extended direct workspace. If direct projection cannot
                settle a valid tendon, it retries with the configured sweep budget and tolerances.
                Direct mode requires at least one iteration and internal rigid-body integration.
                The direct solve is not differentiable.

                In either mode, call :meth:`check_tendon_material` on the output state after stepping
                or replaying a CUDA graph.

            collision_pipeline: Optional :class:`~newton.CollisionPipeline`
                owned by this solver. When given, the solver allocates its own
                contacts buffer (:attr:`contacts`), seeds the pipeline's
                self-contact configuration from the ``particle_self_contact_*``
                parameters, and runs rigid collision detection itself per the
                schedule below; ``step()`` must then receive ``contacts=None``.
            collision_frequency: Iteration frequencies keyed by
                :class:`SolverBase.CollisionSlot`; only used by ``ITERATIONS``
                slots (before iterations k, 2k, and so on).
            collision_frequency_type: In-step detection points keyed by
                :class:`SolverBase.CollisionSlot`; runtime-changeable via
                :meth:`SolverBase.set_collision_frequency`. A slot whose DAT family is
                active may not be ``NONE`` (``RIGID`` with ``rigid_soft_enable_dat``,
                ``SOFT_SELF_CONTACT`` with ``particle_enable_self_contact``); :meth:`step`
                raises otherwise.

        Note:
            - The `integrate_with_external_rigid_solver` argument enables one-way coupling between rigid body and soft body
              solvers. If set to True, the rigid states should be integrated externally, with `state_in` passed to `step`
              representing the previous rigid state and `state_out` representing the current one. Frictional forces are
              computed accordingly.
            - `particle_vertex_contact_buffer_size`, `particle_edge_contact_buffer_size`, `rigid_body_contact_buffer_size`,
              and `rigid_body_particle_contact_buffer_size` are fixed and will not be dynamically resized during runtime.
              Setting them too small may result in undetected collisions (particles) or contact overflow (rigid body
              contacts). Body-particle list overflow uses the complete stored soft-contact buffer as
              a fallback; it cannot recover records lost to overflow of that collision buffer itself.
              Setting them excessively large may increase memory usage and degrade performance.
            - Dahl hysteresis friction for rod angular response is controlled by custom model attributes
              ``model.vbd.dahl_eps_max`` and ``model.vbd.dahl_tau``. Register them with
              ``SolverVBD.register_custom_attributes`` before building the model. Dahl friction is
              enabled only when positive Dahl parameters are authored.
            - Experimental stress relaxation uses VBD custom attributes on shared rod materials.
              Register them before adding materials. Relaxation requires VBD to integrate
              the rigid bodies.

        """
        integrates_rigid_bodies = model.body_count > 0 and not integrate_with_external_rigid_solver
        vbd_attrs = getattr(model, "vbd", None)

        def resolve_scene_attribute(name: str, explicit_value: Any) -> tuple[Any, bool]:
            """Resolve an explicit option before its model custom attribute and default.

            Returns the value and whether it came from the scene (``model.vbd``).
            """
            if explicit_value is not None:
                return explicit_value, False
            model_value = getattr(vbd_attrs, name, None)
            if model_value is None:
                return _SCENE_ATTRIBUTES[name][1], False
            value = model_value.numpy()[0].item()
            usd_name = _SCENE_ATTRIBUTES[name][2]
            if name != "rigid_contact_history" and not (np.isfinite(value) and value >= 0.0):
                raise ValueError(
                    f"Scene-authored {usd_name} (model.vbd.{name}) must be finite and >= 0, got {value}. "
                    f"Fix the scene value or pass {name}= explicitly to SolverVBD."
                )
            return value, True

        if iterations is None:
            scene_iterations = getattr(vbd_attrs, "max_solver_iterations", None)
            iterations = int(scene_iterations.numpy()[0]) if scene_iterations is not None else -1
            if iterations == -1:
                iterations = 10
            elif iterations <= 0:
                raise ValueError(
                    "Scene-authored newton:maxSolverIterations must be positive or -1 (use the default), "
                    f"got {iterations}. Fix the scene value or pass iterations= explicitly to SolverVBD."
                )

        rigid_contact_history, history_from_scene = resolve_scene_attribute(
            "rigid_contact_history", rigid_contact_history
        )
        rigid_contact_history = bool(rigid_contact_history)
        if history_from_scene and not integrates_rigid_bodies:
            # Contact history only applies to rigid bodies integrated by VBD; a scene-authored
            # value must not make body-free or externally integrated models fail.
            rigid_contact_history = False
        rigid_joint_linear_ke = float(resolve_scene_attribute("rigid_joint_linear_ke", rigid_joint_linear_ke)[0])
        rigid_joint_angular_ke = float(resolve_scene_attribute("rigid_joint_angular_ke", rigid_joint_angular_ke)[0])
        rigid_joint_linear_kd = float(resolve_scene_attribute("rigid_joint_linear_kd", rigid_joint_linear_kd)[0])
        rigid_joint_angular_kd = float(resolve_scene_attribute("rigid_joint_angular_kd", rigid_joint_angular_kd)[0])

        if rigid_compliant_alm is not _DEPRECATED_RIGID_COMPLIANT_ALM_UNSET:
            if rigid_compliant_alm is None:
                raise TypeError("rigid_compliant_alm=None is not supported; omit the argument.")
            if not rigid_compliant_alm:
                raise ValueError(
                    "rigid_compliant_alm=False (legacy AVBD) was deprecated in Newton 1.6 and has been removed. "
                    "Omit the argument and author finite material stiffness."
                )
        self.rigid_compliant_alm = True

        # Self-contact margin is the interaction distance; detection queries use margin + gap.
        _sc_margin = particle_self_contact_margin if particle_self_contact_margin is not None else 0.2
        _sc_gap = particle_self_contact_gap if particle_self_contact_gap is not None else 0.0
        if _sc_margin < 0.0:
            raise ValueError(f"particle_self_contact_margin must be >= 0, got {_sc_margin}")
        if _sc_gap < 0.0:
            raise ValueError(f"particle_self_contact_gap must be >= 0, got {_sc_gap}")

        if model.attachment_particle_body_count > 0 and integrate_with_external_rigid_solver:
            raise ValueError(
                "Particle-body attachments require SolverVBD to integrate both endpoints; "
                "integrate_with_external_rigid_solver=True is not supported."
            )

        if not (0.0 < dat_conservative_bound_relaxation < 1.0):
            raise ValueError(
                f"dat_conservative_bound_relaxation must be in (0, 1), got {dat_conservative_bound_relaxation}"
            )
        self.dat_conservative_bound_relaxation = dat_conservative_bound_relaxation
        # Set before super().__init__: _default_collision_frequency_type (AUTO
        # resolution) reads them as soon as the base class is constructed.
        self.particle_enable_self_contact = particle_enable_self_contact
        self.rigid_soft_enable_dat = rigid_soft_enable_dat

        # With an owned pipeline, seed its self-contact configuration from the solver's
        # parameters before the base class allocates the owned Contacts buffer.
        if collision_pipeline is not None and particle_enable_self_contact:
            collision_pipeline.init_soft_self_contact(
                margin=_sc_margin,
                gap=_sc_gap,
                rest_shape_exclusion_radius=particle_rest_shape_contact_exclusion_radius,
                vertex_buffer_pre_alloc=particle_vertex_contact_buffer_size,
                edge_buffer_pre_alloc=particle_edge_contact_buffer_size,
                edge_edge_parallel_epsilon=particle_edge_parallel_epsilon,
                topological_filter_threshold=particle_topological_contact_filter_threshold,
                external_vertex_filter_map=particle_external_vertex_contact_filtering_map,
                external_edge_filter_map=particle_external_edge_contact_filtering_map,
            )

        super().__init__(
            model,
            collision_pipeline=collision_pipeline,
            collision_frequency=collision_frequency,
            collision_frequency_type=collision_frequency_type,
        )
        self._empty_mesh_recovery = empty_mesh_recovery(model.device.alias)
        # Bodies integrated by another solver get their gravity there.
        self._validate_body_gravity_scale(applies_scale=not integrates_rigid_bodies)
        # The solver's warm-start setting is authoritative for an owned pipeline:
        # multiplier restores ride the pipeline's matched contact indices, so
        # history without matching silently cold-starts every refresh (k times per
        # step under rigid ITERATIONS). Matching is fixed at pipeline construction,
        # so surface the mismatch instead of repairing it.
        if (
            collision_pipeline is not None
            and rigid_contact_history
            and collision_pipeline.contact_matching == "disabled"
        ):
            raise ValueError(
                "SolverVBD(rigid_contact_history=True) with an owned pipeline requires contact "
                "matching for the warm-start restore; construct the pipeline with "
                "contact_matching='latest' (or 'sticky' for persistent friction anchors). "
                "Alternatively, set rigid_contact_history=False."
                + (
                    " The value came from the scene (model.vbd.rigid_contact_history, "
                    "newton:vbd:rigid:contactHistory); passing rigid_contact_history=False overrides it."
                    if history_from_scene
                    else ""
                )
            )
        # Per-step schedule cache; refreshed at every step() so runtime
        # set_collision_frequency() changes take effect at the next step.
        self._self_contact_mode_this_step, self._self_contact_freq_this_step = self._resolve_self_contact_schedule()
        effective_deterministic = deterministic if deterministic is not None else wp.config.deterministic
        self._ordered_self_contact = effective_deterministic == wp.DeterministicMode.RUN_TO_RUN
        # Body-particle contact accumulation: per-record atomics over the active prefix by default;
        # deterministic modes use the per-particle gather, which needs no atomics.
        self._particle_contact_use_gather = effective_deterministic != wp.DeterministicMode.NOT_GUARANTEED
        particle_deterministic_max_records = 0
        self._predictor_max_records = 0
        coupling_deterministic_max_records = 0
        if effective_deterministic != wp.DeterministicMode.NOT_GUARANTEED:
            # Warp assigns stable rows to the predictor's atomic counter and
            # reduces up to four particle updates per projected contact.
            self._predictor_max_records = 4
            if model.attachment_particle_body_count > 0:
                attachment_particles = model.attachment_particle_body_particle.numpy()
                attachment_records = int(np.bincount(attachment_particles, minlength=model.particle_count).max())
                particle_deterministic_max_records = max(
                    particle_deterministic_max_records,
                    attachment_records,
                )
            if particle_enable_self_contact:
                self._predictor_max_records = max(
                    4, particle_vertex_contact_buffer_size, particle_edge_contact_buffer_size
                )
                edge_iterations = (
                    particle_edge_contact_buffer_size + NUM_THREADS_PER_COLLISION_PRIMITIVE - 1
                ) // NUM_THREADS_PER_COLLISION_PRIMITIVE
                vertex_iterations = (
                    particle_vertex_contact_buffer_size + NUM_THREADS_PER_COLLISION_PRIMITIVE - 1
                ) // NUM_THREADS_PER_COLLISION_PRIMITIVE
                force_records = 2 * edge_iterations + 4 * vertex_iterations
                if model.shape_count > 0:
                    force_records += 1
                particle_deterministic_max_records = max(
                    particle_deterministic_max_records,
                    force_records,
                )
                coupling_deterministic_max_records = 2 * edge_iterations + 3 * vertex_iterations
        if model.particle_count > 0:
            if particle_enable_self_contact:
                # This isolated kernel only reduces bounded minima. No floating
                # sums or consumed counters require Warp's recorded reductions.
                self._set_module_options(
                    {"deterministic": wp.DeterministicMode.NOT_GUARANTEED, "fast_math": enable_fast_math},
                    module=apply_planar_truncation_parallel_by_collision.module,
                )
            self._set_module_options(
                {
                    "deterministic": effective_deterministic,
                    "deterministic_max_records": particle_deterministic_max_records,
                    "fast_math": enable_fast_math,
                },
                module=particle_vbd_kernels,
            )
            self._set_module_options(
                {"deterministic": effective_deterministic, "deterministic_max_records": self._predictor_max_records},
                module=contact_predictor,
            )
        self._set_module_options(
            {
                "deterministic": effective_deterministic,
                "deterministic_max_records": coupling_deterministic_max_records,
            },
            module=vbd_coupling_kernels,
        )

        options = {"deterministic": effective_deterministic, "deterministic_max_records": 0}
        if integrates_rigid_bodies:
            rigid_modules = (
                rigid_vbd_kernels,
                accumulate_body_body_contacts_per_body.module,
                compute_rigid_contact_forces.module,
                update_duals_body_body_contacts.module,
                create_update_duals_body_body_contacts(False).module,
            )
            for module in rigid_modules:
                self._set_module_options(options, module=module)
            self._set_module_options(options | {"fast_math": enable_fast_math}, module=update_duals_joint.module)
        if model.joint_count > 0:
            self._set_module_options(
                {"deterministic": effective_deterministic, "deterministic_max_records": 0},
                module=xpbd_kernels,
            )

        # Common parameters
        self.iterations = iterations
        self.friction_epsilon = friction_epsilon
        self.rigid_soft_contact_use_log_barrier = bool(rigid_soft_contact_use_log_barrier)

        self.tendon_max_sweeps = tendon_max_sweeps
        self.tendon_settle_tol = tendon_settle_tol
        self.tendon_settle_atol = tendon_settle_atol
        self.tendon_activation_tol = tendon_activation_tol
        self.tendon_material_direct = tendon_material_direct
        if tendon_material_direct and (iterations < 1 or integrate_with_external_rigid_solver):
            raise ValueError("Direct tendon material solving requires iterations >= 1 and internal rigid integration")
        # Rigid integration mode: when True, rigid bodies are integrated by an external
        # solver (one-way coupling). SolverVBD will not move rigid bodies, but can still
        # participate in particle-rigid interaction on the particle side.
        self.integrate_with_external_rigid_solver = integrate_with_external_rigid_solver
        self._integrates_rigid_bodies = integrates_rigid_bodies
        self._recovery_step_start_q = None
        self._recovery_body = None
        if integrates_rigid_bodies and model._texture_sdf_data is not None and model._texture_sdf_data.shape[0] > 0:
            self._recovery_step_start_q = wp.empty_like(model.body_q)
            self._recovery_body = wp.zeros(model.body_count, dtype=int, device=model.device)

        self._init_membrane_plasticity()
        self._init_bending_plasticity()
        # Coupled views have ownership masks. Their parent already carries inactive histories.
        self._inactive_plastic_histories = []
        if (
            model.tri_count
            and not self._membrane_plasticity_enabled
            and getattr(model, "_triangle_state_owned", None) is None
            and model._attribute_spec("vbd:tri_membrane_plastic_metric") is not None
        ):
            self._inactive_plastic_histories.append("tri_membrane_plastic_metric")
        if (
            model.edge_count
            and not self._bending_plasticity_enabled
            and getattr(model, "_edge_state_owned", None) is None
            and model._attribute_spec("vbd:edge_plastic_angle") is not None
        ):
            self._inactive_plastic_histories.append("edge_plastic_angle")

        # Initialize particle system
        self._init_particle_system(
            model,
            particle_enable_self_contact,
            _sc_margin,
            _sc_gap,
            particle_vertex_contact_buffer_size,
            particle_edge_contact_buffer_size,
            particle_edge_parallel_epsilon,
            particle_enable_tile_solve,
            particle_topological_contact_filter_threshold,
            particle_rest_shape_contact_exclusion_radius,
            particle_external_vertex_contact_filtering_map,
            particle_external_edge_contact_filtering_map,
            enable_fast_math,
        )

        # Routed tendon geometry and material state are shared with XPBD; VBD
        # evaluates their force and Hessian contributions natively.
        self._init_tendon_state(model)

        # Initialize rigid body system and rigid-particle (body-particle) interaction state
        self._init_rigid_system(
            model,
            rigid_avbd_alpha,
            rigid_avbd_gamma,
            rigid_avbd_joint_alpha,
            rigid_avbd_contact_alpha,
            rigid_contact_history,
            rigid_body_contact_buffer_size,
            rigid_body_particle_contact_buffer_size,
            rigid_joint_linear_ke,
            rigid_joint_angular_ke,
            rigid_joint_linear_kd,
            rigid_joint_angular_kd,
        )

        # Pack relaxation only after canonical rod DOF and material validation in _init_rigid_system.
        relaxation = self._rod_relaxation_values()
        self._enable_rod_visco: bool = relaxation is not None
        self._has_rod_visco_history = (
            integrates_rigid_bodies
            and model.joint_count > 0
            and model._has_rod_joints  # pyright: ignore[reportPrivateUsage]
            and model.rod_material_count > 0
            and isinstance(model.attribute_specs.get("vbd:relaxation_history"), _RodHistorySpec)
        )
        if self._enable_rod_visco and not self._has_rod_visco_history:
            raise ValueError(_ROD_HISTORY_NOT_RESERVED)
        if self._has_rod_visco_history:
            self._set_module_options(options, module=prepare_rod_visco_step.module)
        self._joint_visco = (
            wp.empty(0, dtype=wp.mat44, device=self.device)
            if relaxation is None
            else wp.array(relaxation, dtype=wp.mat44, device=self.device)
        )
        # Frozen branch sums: (bend, twist, stretch stiffness, input twist angle) and a rounded strain center with its residual force.
        self._joint_visco_step = wp.zeros(self._joint_visco.shape[0], dtype=wp.vec4, device=self.device)
        self._joint_visco_center = wp.zeros(self._joint_visco.shape[0], dtype=wp.vec4, device=self.device)
        self._joint_visco_center_force = wp.zeros(self._joint_visco.shape[0], dtype=wp.vec4, device=self.device)

        self._solve_rigid_body_kernel = create_solve_rigid_body(
            model.tendon_count > 0,
            integrates_rigid_bodies and self.joint_constraint_count > 0,
            self._enable_rod_visco,
        )
        if integrates_rigid_bodies:
            self._set_module_options(
                options | {"fast_math": enable_fast_math}, module=self._solve_rigid_body_kernel.module
            )

        self.particle_contact_initialization = particle_contact_initialization
        self._contact_predictor = None
        if particle_contact_initialization and model.particle_count:
            self._contact_predictor = contact_predictor.ContactPredictor(self)

        attachment_count = model.attachment_particle_body_count
        self._attachment_particle_body_lambda = wp.zeros(attachment_count, dtype=wp.vec3, device=self.device)
        self._attachment_particle_body_rho = wp.zeros(attachment_count, dtype=float, device=self.device)

        self._has_joint_mimics = self._integrates_rigid_bodies and has_supported_joint_mimics(model, "SolverVBD")
        self._joint_mimics = None
        if self._has_joint_mimics:
            self._joint_mimics = JointMimicData()
            for name in (
                "joint_type",
                "joint_enabled",
                "joint_parent",
                "joint_child",
                "joint_X_p",
                "joint_X_c",
                "joint_qd_start",
                "joint_dof_dim",
                "joint_axis",
                "joint_mimic_joint",
                "joint_mimic_coeffs",
                "body_com",
            ):
                setattr(self._joint_mimics, name, getattr(model, name))
            # Use the colors VBD solves by; model.body_colors may be unset when groups are assigned directly.
            self._joint_mimics.body_colors = self._body_color
            self._joint_mimics.linear_ke = self.rigid_joint_linear_ke
            self._joint_mimics.angular_ke = self.rigid_joint_angular_ke
            self._joint_mimics.lambda_ = wp.zeros((model.joint_count, 6), dtype=float, device=self.device)
            self._joint_mimics.rho = wp.zeros((model.joint_count, 6), dtype=float, device=self.device)
            self._joint_mimics.joint_angle_prev = self.joint_angle_prev
            self._set_module_options(options, module=accumulate_joint_mimics.module)

        # Initialize rigid penetration-free (DAT) truncation state
        self._init_rigid_penetration_free(model, rigid_soft_dat_use_interval_arithmetic)

        # Controls whether the next step() refreshes contact state derived from
        # the Contacts buffer or reuses the current rigid/body-particle contact state.
        # Defaults to True and is reset to True when consumed by step().
        self._update_rigid_history = True

        # Contact-frame setup requests one joint-aware angular-conditioning refresh.
        self._refresh_contact_angular_conditioning = False

        # Warn after validation so warnings-as-errors do not mask invalid inputs.
        if rigid_compliant_alm is not _DEPRECATED_RIGID_COMPLIANT_ALM_UNSET:
            warnings.warn(
                "SolverVBD(rigid_compliant_alm=True) is deprecated as of Newton 1.9 and has no effect; "
                "omit the argument. Compliant ALM is the only rigid formulation.",
                NewtonDeprecationWarning,
                stacklevel=_external_warning_stacklevel(),
            )
        for name, value in (
            ("rigid_avbd_alpha", rigid_avbd_alpha),
            ("rigid_avbd_joint_alpha", rigid_avbd_joint_alpha),
            ("rigid_avbd_contact_alpha", rigid_avbd_contact_alpha),
            ("rigid_avbd_gamma", rigid_avbd_gamma),
        ):
            if value is not None:
                warnings.warn(
                    f"SolverVBD({name}=...) is deprecated as of Newton 1.9 and will be removed in a "
                    "future release; omit the argument.",
                    NewtonDeprecationWarning,
                    stacklevel=_external_warning_stacklevel(),
                )

    def _init_particle_system(
        self,
        model: Model,
        particle_enable_self_contact: bool,
        particle_self_contact_margin: float,
        particle_self_contact_gap: float,
        particle_vertex_contact_buffer_size: int,
        particle_edge_contact_buffer_size: int,
        particle_edge_parallel_epsilon: float,
        particle_enable_tile_solve: bool,
        particle_topological_contact_filter_threshold: int,
        particle_rest_shape_contact_exclusion_radius: float,
        particle_external_vertex_contact_filtering_map: dict | None,
        particle_external_edge_contact_filtering_map: dict | None,
        enable_fast_math: bool,
    ):
        """Initialize particle-specific data structures and settings."""
        # Early exit if no particles
        if model.particle_count == 0:
            return

        self.particle_topological_contact_filter_threshold = particle_topological_contact_filter_threshold
        self.particle_rest_shape_contact_exclusion_radius = particle_rest_shape_contact_exclusion_radius

        # Particle state storage
        self.particle_q_prev = wp.zeros_like(
            model.particle_q, device=self.device
        )  # per-substep previous q (for velocity)
        # Particle pose at the start of the coupled entry step, paired with
        # ``_coupling_body_q_prev_snapshot`` by the coupling harvest hooks.
        self._coupling_particle_q_prev_snapshot = wp.clone(model.particle_q, device=self.device)
        self.inertia = wp.zeros_like(model.particle_q, device=self.device)  # inertial target positions

        # Particle adjacency info: reuse the shared device copy built once at finalize (the VBD
        # solver and the collision pipeline both use it, so it is uploaded only once).
        if self.model.soft_mesh_adjacency_device is None:
            raise ValueError("model.soft_mesh_adjacency_device is missing; finalize the model with ModelBuilder.")
        self.particle_adjacency = self.model.soft_mesh_adjacency_device

        # Self-contact settings (particle_enable_self_contact is set pre-super)
        self.particle_self_contact_margin = particle_self_contact_margin
        self.particle_self_contact_gap = particle_self_contact_gap
        # Detection query radius; margin is the interaction distance (surface offset).
        self._self_contact_query_radius = particle_self_contact_margin + particle_self_contact_gap
        self.particle_q_rest = model.particle_q

        # Tile solve settings
        if model.device.is_cpu and particle_enable_tile_solve and wp.config.log_level <= wp.LOG_DEBUG:
            logger.info("Tiled solve requires model.device='cuda'. Tiled solve is disabled.")

        self.use_particle_tile_solve = particle_enable_tile_solve and model.device.is_cuda
        # One tiled elasticity kernel, specialized at code generation from static model data.
        # Element materials are static solver inputs; rebuild the solver after changing triangle
        # or edge stiffness so the specialization is recomputed.
        self._tiled_elasticity_kernel = None
        self._tiled_elasticity_particles_per_block = 1
        if self.use_particle_tile_solve:
            include_tets = model.tet_count > 0
            include_triangles = not _is_tet_only_elasticity_model(model)
            two_particles_per_warp = not include_tets
            self._tiled_elasticity_kernel = make_solve_elasticity_tile(
                include_triangles,
                include_tets,
                two_particles_per_warp,
                bending_plasticity=self._bending_plasticity_enabled,
            )
            self._set_module_options({"fast_math": enable_fast_math}, module=self._tiled_elasticity_kernel.module)
            self._tiled_elasticity_particles_per_block = 2 if two_particles_per_warp else 1
        self._self_contact_gather = None
        if particle_enable_self_contact:
            self._self_contact_edge_edge_parallel_epsilon = particle_edge_parallel_epsilon

            if self.collision_pipeline is not None:
                collision_info = self._pipeline_contacts.soft_self_contact_data
            else:
                self.trimesh_collision_detector = TriMeshCollisionDetector(
                    self.model,
                    init_collision_info=True,
                    vertex_collision_buffer_pre_alloc=particle_vertex_contact_buffer_size,
                    edge_collision_buffer_pre_alloc=particle_edge_contact_buffer_size,
                    edge_edge_parallel_epsilon=particle_edge_parallel_epsilon,
                    topological_contact_filter_threshold=particle_topological_contact_filter_threshold,
                    external_vertex_triangle_filtering_map=particle_external_vertex_contact_filtering_map,
                    external_edge_edge_filtering_map=particle_external_edge_contact_filtering_map,
                )
                collision_info = self.trimesh_collision_detector.collision_info

            self.trimesh_collision_info = collision_info
            if self._ordered_self_contact:
                self._set_module_options(
                    {"deterministic": wp.DeterministicMode.RUN_TO_RUN, "fast_math": enable_fast_math},
                    module=self_contact,
                )
                self._self_contact_gather = self_contact.SelfContactGather(model, collision_info)

            self.particle_self_contact_evaluation_kernel_launch_size = max(
                self.model.particle_count * NUM_THREADS_PER_COLLISION_PRIMITIVE,
                self.model.edge_count * NUM_THREADS_PER_COLLISION_PRIMITIVE,
            )
        else:
            self.particle_self_contact_evaluation_kernel_launch_size = None

        # Particle force and hessian storage
        self.particle_forces = wp.zeros(self.model.particle_count, dtype=wp.vec3, device=self.device)
        self.particle_hessians = wp.zeros(self.model.particle_count, dtype=wp.mat33, device=self.device)

        # Validation
        if not any(group.size for group in model.particle_color_groups):
            raise ValueError(
                "SolverVBD requires at least one nonempty group in model.particle_color_groups. "
                "Call ModelBuilder.color() or ModelBuilder.set_coloring() before ModelBuilder.finalize()."
            )

        self.pos_prev_collision_detection = wp.zeros_like(model.particle_q, device=self.device)
        self.particle_displacements = wp.zeros(self.model.particle_count, dtype=wp.vec3, device=self.device)
        self.truncation_ts = wp.zeros(self.model.particle_count, dtype=float, device=self.device)

    def _init_rigid_system(
        self,
        model: Model,
        rigid_avbd_alpha: float | None,
        rigid_avbd_gamma: float | None,
        rigid_avbd_joint_alpha: float | None,
        rigid_avbd_contact_alpha: float | None,
        rigid_contact_history: bool,
        rigid_body_contact_buffer_size: int,
        rigid_body_particle_contact_buffer_size: int,
        rigid_joint_linear_ke: float,
        rigid_joint_angular_ke: float,
        rigid_joint_linear_kd: float,
        rigid_joint_angular_kd: float,
    ) -> None:
        """Initialize rigid-body VBD data structures and settings.

        This includes:
          - Rigid-only compliant-ALM joint/contact state
          - Shared interaction state for body-particle (rigid-particle) soft contacts
        """
        # Validate rigid constraint parameters
        if rigid_avbd_alpha is not None and not (0.0 <= rigid_avbd_alpha <= 1.0):
            raise ValueError(f"rigid_avbd_alpha must be in [0, 1], got {rigid_avbd_alpha}")
        if rigid_avbd_joint_alpha is not None and not (0.0 <= rigid_avbd_joint_alpha <= 1.0):
            raise ValueError(f"rigid_avbd_joint_alpha must be in [0, 1], got {rigid_avbd_joint_alpha}")
        if rigid_avbd_contact_alpha is not None and not (0.0 <= rigid_avbd_contact_alpha <= 1.0):
            raise ValueError(f"rigid_avbd_contact_alpha must be in [0, 1], got {rigid_avbd_contact_alpha}")
        if rigid_avbd_gamma is None:
            rigid_avbd_gamma = 0.999
        elif not (0.0 <= rigid_avbd_gamma <= 1.0):
            raise ValueError(f"rigid_avbd_gamma must be in [0, 1], got {rigid_avbd_gamma}")
        if rigid_joint_linear_ke < 0:
            raise ValueError(f"rigid_joint_linear_ke must be >= 0, got {rigid_joint_linear_ke}")
        if rigid_joint_angular_ke < 0:
            raise ValueError(f"rigid_joint_angular_ke must be >= 0, got {rigid_joint_angular_ke}")
        _validate_compliant_alm_material_coefficient(rigid_joint_linear_ke, "rigid_joint_linear_ke")
        _validate_compliant_alm_material_coefficient(rigid_joint_angular_ke, "rigid_joint_angular_ke")
        _validate_compliant_alm_material_coefficient(
            rigid_joint_linear_kd, "rigid_joint_linear_kd", allow_negative=True
        )
        _validate_compliant_alm_material_coefficient(
            rigid_joint_angular_kd, "rigid_joint_angular_kd", allow_negative=True
        )
        self.rigid_avbd_gamma = rigid_avbd_gamma
        self._validate_contact_materials()
        self._validate_compliant_joint_dof_materials()

        # Joint alpha precedence: joint override > shared override > default.
        # Compliant ALM defaults to the raw material residual (alpha=0).
        if rigid_avbd_joint_alpha is not None:
            self.rigid_joint_alpha = rigid_avbd_joint_alpha
        elif rigid_avbd_alpha is not None:
            self.rigid_joint_alpha = rigid_avbd_alpha
        else:
            self.rigid_joint_alpha = 0.0
        self.rigid_contact_history = rigid_contact_history
        # Contact alpha precedence: contact override > shared override > default.
        # It controls only residual stabilization.
        if rigid_avbd_contact_alpha is not None:
            self.rigid_contact_alpha = rigid_avbd_contact_alpha
        elif rigid_avbd_alpha is not None:
            self.rigid_contact_alpha = rigid_avbd_alpha
        else:
            self.rigid_contact_alpha = 0.0

        # Joint constraint stiffness and damping for non-rod structural joints
        self.rigid_joint_linear_ke = rigid_joint_linear_ke
        self.rigid_joint_angular_ke = rigid_joint_angular_ke
        self.rigid_joint_linear_kd = max(0.0, rigid_joint_linear_kd)
        self.rigid_joint_angular_kd = max(0.0, rigid_joint_angular_kd)

        # Per-body color from the groups VBD solves by (``model.body_colors`` may be unset when the groups are
        # assigned directly); compliant contacts between same-color dynamic bodies use a conservative metric.
        body_color = np.full(model.body_count, -1, dtype=np.int32)
        for color, group in enumerate(model.body_color_groups):
            body_color[group.numpy()] = color
        self._body_color = wp.array(body_color, dtype=wp.int32, device=self.device)

        # -------------------------------------------------------------
        # Rigid-only solver state (used when SolverVBD integrates bodies)
        # -------------------------------------------------------------
        if self._integrates_rigid_bodies:
            # The first step's State establishes pose history; reset marks selected
            # worlds for a new baseline. Final slot: entities without a world.
            history_mask_size = model.world_count + 1
            self._rigid_pose_rebaseline_mask = wp.ones(history_mask_size, dtype=wp.bool, device=self.device)
            # Contact-reset state is consumed only by the warm-start refresh, so
            # allocate it (and let the reset kernel write it) only when enabled.
            if self.rigid_contact_history:
                self._contact_history_reset_mask = wp.zeros(history_mask_size, dtype=wp.bool, device=self.device)
                self._contact_history_reset_pending = wp.zeros(1, dtype=wp.int32, device=self.device)
            else:
                self._contact_history_reset_mask = None
                self._contact_history_reset_pending = None

            # Deterministic fallbacks for inspection before the first step overwrites them.
            self.body_q_prev = wp.clone(model.body_q, device=self.device)
            self._coupling_body_q_prev_snapshot = wp.clone(model.body_q, device=self.device)
            self.body_inertia_q = wp.zeros_like(model.body_q, device=self.device)  # inertial target poses

            # Adjacency and dimensions
            joint_constraint_dim = self._init_joint_constraint_layout()
            self.rigid_adjacency = self._compute_rigid_force_element_adjacency(model, joint_constraint_dim)
            self.tendon_adjacency = self._compute_tendon_force_element_adjacency(model, body_color).to(self.device)
            (
                self.body_particle_attachment_offsets,
                self.body_particle_attachment_indices,
            ) = self._compute_body_particle_attachment_adjacency(model)

            # Pack two vec3 and three mat33 fields for one clear.
            body_count = model.body_count
            self._body_contact_scratch = wp.zeros((11, body_count, 3), dtype=float, device=self.device)
            self.body_forces = self._body_contact_scratch[0].view(wp.vec3)
            self.body_torques = self._body_contact_scratch[1].view(wp.vec3)
            # Hessian slices store consecutive per-body matrices, not scratch[row, body] matrix rows.
            self.body_hessian_ll = self._body_contact_scratch[2:5].reshape((body_count, 3, 3)).view(wp.mat33)
            self.body_hessian_al = self._body_contact_scratch[5:8].reshape((body_count, 3, 3)).view(wp.mat33)
            self.body_hessian_aa = self._body_contact_scratch[8:11].reshape((body_count, 3, 3)).view(wp.mat33)

            # Persistent scratch for joint_f accumulation
            self._body_f_for_integration = wp.zeros(model.body_count, dtype=wp.spatial_vector, device=self.device)

            # Free joints add no constraint: only joint constraints change a body's contact-free compliance.
            angular_compliance_capacity = (
                model.body_count if self.joint_constraint_count > 0 and model.shape_count > 0 else 0
            )
            self.body_contact_free_angular_compliance = wp.zeros(
                angular_compliance_capacity, dtype=wp.mat33, device=self.device
            )

            # Per-body contact lists (CSR-like: per-body counts + flat index array).
            # Tight: pre_alloc = 0 when the contact source is absent (no shapes / no particles).
            bb_pre_alloc = rigid_body_contact_buffer_size if model.shape_count > 0 else 0
            self.body_body_contact_buffer_pre_alloc = bb_pre_alloc
            self.body_body_contact_counts = wp.zeros(model.body_count, dtype=wp.int32, device=self.device)
            self.body_body_contact_indices = wp.zeros(
                model.body_count * bb_pre_alloc, dtype=wp.int32, device=self.device
            )
            # Body pair (body0, body1) of each list entry's contact, and whether both are dynamic bodies of one color.
            self.body_body_contact_bodies = wp.zeros(
                model.body_count * bb_pre_alloc, dtype=wp.vec3i, device=self.device
            )
            self.body_body_contact_overflow_max = wp.zeros(1, dtype=wp.int32, device=self.device)

            bp_pre_alloc = (
                rigid_body_particle_contact_buffer_size if model.shape_count > 0 and model.particle_count > 0 else 0
            )
            self.body_particle_contact_buffer_pre_alloc = bp_pre_alloc
            # Large cloths need more lanes to accumulate their contacts onto each rigid body.
            self._body_particle_contact_threads = (
                128 if self.device.is_cuda and model.particle_count // max(model.body_count, 1) >= 4096 else 4
            )
            self.body_particle_contact_counts = wp.zeros(model.body_count, dtype=wp.int32, device=self.device)
            self.body_particle_contact_indices = wp.zeros(
                model.body_count * bp_pre_alloc, dtype=wp.int32, device=self.device
            )
            self.body_particle_contact_overflow_max = wp.zeros(1, dtype=wp.int32, device=self.device)

            # Launch dimensions are fixed for the solver's lifetime.
            self._rigid_body_block_dim = _select_rigid_block_dim(model.body_count, self.device)
            self._rigid_joint_block_dim = _select_rigid_block_dim(model.joint_count, self.device)
            self._rigid_color_block_dims = tuple(
                (
                    _select_rigid_block_dim(group.size, self.device),
                    _select_rigid_block_dim(group.size * _NUM_CONTACT_THREADS_PER_BODY, self.device),
                    _select_rigid_block_dim(group.size * self._body_particle_contact_threads, self.device),
                )
                for group in model.body_color_groups
            )

            # Joint material data and compliant-ALM state.
            (
                self.joint_material_k,
                self.joint_rho,
                self.joint_penalty_kd,
            ) = self._init_joint_materials()
            self._init_structural_k()
            self.joint_rest_angle = self._init_joint_rest_angle()
            self.joint_angle_prev = wp.clone(self.joint_rest_angle)

            # Body-body contact state (pre-allocated in __init__ when possible, resized on first step otherwise).
            self.body_body_contact_normal_rho = wp.zeros(0, dtype=float, device=self.device)
            self.body_body_contact_material_ke = wp.zeros(0, dtype=float, device=self.device)
            self.body_body_contact_material_kd = wp.zeros(0, dtype=float, device=self.device)
            # Friction record per contact: (sliding, torsional, rolling).
            self.body_body_contact_material_mu = wp.zeros(0, dtype=wp.vec3, device=self.device)
            self.body_body_contact_tangent_rho = wp.zeros(0, dtype=wp.mat22, device=self.device)
            self.body_body_contact_torsional_rho = wp.zeros(0, dtype=float, device=self.device)
            self.body_body_contact_rolling_rho = wp.zeros(0, dtype=wp.mat22, device=self.device)
            self.body_body_contact_lambda = wp.zeros(0, dtype=wp.vec3, device=self.device)
            self.body_body_contact_lambda_angular = wp.zeros(0, dtype=wp.vec3, device=self.device)
            self.body_body_contact_C0 = wp.zeros(0, dtype=wp.vec3, device=self.device)

            # Rigid contact warm-start buffers.
            self._prev_contact_lambda = None
            self._prev_contact_lambda_angular = None
            self._prev_contact_normal = None
            # ``[buffer id, contact generation]`` of the snapshotted contact set, on the
            # device so captured graphs replay it. Generations count collision passes
            # per buffer, so each buffer gets its own positive id.
            self._prev_contact_frame = None
            self._contact_history_buffer_ids: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
            self._last_contact_history_buffer_id = 0  # CONTACT_HISTORY_NO_BUFFER; real ids start at 1

            # Joint augmented-Lagrangian state (vec3, per-joint, bilateral)
            self.joint_lambda_lin = wp.zeros(model.joint_count, dtype=wp.vec3, device=self.device)
            self.joint_lambda_ang = wp.zeros(model.joint_count, dtype=wp.vec3, device=self.device)
            self.joint_C0_lin = wp.zeros(model.joint_count, dtype=wp.vec3, device=self.device)
            self.joint_C0_ang = wp.zeros(model.joint_count, dtype=wp.vec3, device=self.device)
            # Shared directional support; drive and limit derive separate rho policies.
            self.joint_drive_limit_support = wp.zeros(model.joint_dof_count, dtype=float, device=self.device)
            # Bilateral drive dual, cleared whenever the drive row stops existing.
            self.joint_drive_lambda = wp.zeros(model.joint_dof_count, dtype=float, device=self.device)
            # Unilateral limit dual, held separately from the drive so neither can
            # destroy the other's reaction. Sign encodes the bound: >0 upper, <0 lower.
            self.joint_limit_lambda = wp.zeros(model.joint_dof_count, dtype=float, device=self.device)

            # Dahl friction state (rod angular hysteresis, persistent across timesteps)
            self.joint_sigma_prev = wp.zeros(model.joint_count, dtype=wp.vec3, device=self.device)
            self.joint_kappa_prev = wp.zeros(model.joint_count, dtype=wp.vec3, device=self.device)
            self.joint_dkappa_prev = wp.zeros(model.joint_count, dtype=wp.vec3, device=self.device)

            # Pre-computed Dahl parameters (frozen during iterations, updated per timestep)
            self.joint_sigma_start = wp.zeros(model.joint_count, dtype=wp.vec3, device=self.device)
            self.joint_C_fric = wp.zeros(model.joint_count, dtype=wp.vec3, device=self.device)

            # Dahl friction: registered custom attributes are inert until enabled by positive values.
            vbd_attrs: Any = getattr(model, "vbd", None)
            has_dahl = (
                model.joint_count > 0
                and vbd_attrs is not None
                and hasattr(vbd_attrs, "dahl_eps_max")
                and hasattr(vbd_attrs, "dahl_tau")
            )
            if has_dahl:
                self.joint_dahl_eps_max = vbd_attrs.dahl_eps_max
                self.joint_dahl_tau = vbd_attrs.dahl_tau
                dahl_eps_max = self._to_numpy(self.joint_dahl_eps_max, dtype=float)
                dahl_tau = self._to_numpy(self.joint_dahl_tau, dtype=float)
                self.enable_dahl_friction = bool(np.any((dahl_eps_max > 0.0) & (dahl_tau > 0.0)))
            else:
                self.joint_dahl_eps_max = wp.zeros(model.joint_count, dtype=float, device=self.device)
                self.joint_dahl_tau = wp.zeros(model.joint_count, dtype=float, device=self.device)
                self.enable_dahl_friction = False

            # Per-joint DER rest invariants, refreshed at init and on model change
            # (see _refresh_rod_rest_bend_twist_cache): the parent-local rest
            # curvature binormal (bend) and the rest transported-material twist.
            # Rod joints use local +Z as the material tangent (a SolverVBD convention).
            self.joint_rod_rest_kb_local = wp.zeros(model.joint_count, dtype=wp.vec3, device=self.device)
            self.joint_rod_rest_twist = wp.zeros(model.joint_count, dtype=float, device=self.device)
            self._refresh_rod_rest_bend_twist_cache()

        # -------------------------------------------------------------
        # Body-particle interaction shared state.
        # -------------------------------------------------------------
        self.body_particle_contact_material_ke = wp.zeros(0, dtype=float, device=self.device)
        self.body_particle_contact_material_kd = wp.zeros(0, dtype=float, device=self.device)
        self.body_particle_contact_material_mu = wp.zeros(0, dtype=float, device=self.device)
        self._particle_contact_head = wp.full(model.particle_count, -1, dtype=wp.int32, device=self.device)
        self._particle_contact_next = wp.empty(0, dtype=wp.int32, device=self.device)
        self._particle_contact_adjacency_initialized = False
        self._particle_contact_worker_count = 0
        if model.particle_count > 0 and model.shape_count > 0:
            # Not shape_count * particle_count: that counts cross-world pairs, so it is quadratic in
            # world count and can exceed Warp's int32 array shape limit. A hint only -- the first step
            # grows this to contacts.soft_contact_max, raising if capture cannot allocate.
            self._init_body_particle_contact_state(_count_soft_particle_rigid_contact_pairs(model))

        # Kinematic body support: create effective inv_mass / inv_inertia arrays
        # with kinematic bodies zeroed out.
        self._init_kinematic_state()

        # Pre-allocate body-body contact buffers when the contact capacity is
        # already known; otherwise lazy allocation handles the first step.
        rcm = getattr(model, "rigid_contact_max", 0) or 0
        if rcm > 0 and self._integrates_rigid_bodies:
            self._init_body_body_contact_state(rcm)
            if (
                self.rigid_contact_history
                or self._resolved_collision_frequency_type(SolverBase.CollisionSlot.RIGID)
                == SolverBase.CollisionFrequencyType.ITERATIONS
            ):
                self._init_rigid_contact_warmstart(rcm)

        # Persistent contact-query outputs; per-contact arrays grow on demand.
        self._rigid_contact_body0 = wp.full(0, -1, dtype=wp.int32, device=self.device)
        self._rigid_contact_body1 = wp.full(0, -1, dtype=wp.int32, device=self.device)
        self._rigid_contact_point0_world = wp.zeros(0, dtype=wp.vec3, device=self.device)
        self._rigid_contact_point1_world = wp.zeros(0, dtype=wp.vec3, device=self.device)
        self._rigid_contact_pure_torque_on_body1 = wp.zeros(0, dtype=wp.vec3, device=self.device)
        self._rigid_contact_zero_count = wp.zeros(1, dtype=wp.int32, device=self.device)
        self._rigid_contact_zero_force = wp.zeros(0, dtype=wp.vec3, device=self.device)

        # Validation
        has_body_coloring = len(model.body_color_groups) > 0

        if self._integrates_rigid_bodies and not has_body_coloring:
            raise ValueError(
                "model.body_color_groups is empty but rigid bodies are present! When using the SolverVBD you must call ModelBuilder.color() "
                "or ModelBuilder.set_coloring() before calling ModelBuilder.finalize()."
            )

    @override
    def notify_model_changed(self, flags: ModelFlags | int) -> None:
        """Refresh solver caches affected by the specified model-property flags.

        Joint-owned mimic references and coefficients use
        :attr:`~newton.ModelFlags.JOINT_PROPERTIES` in VBD. This flag refreshes
        their array bindings and clears their multipliers.

        CUDA graph capture skips host validation of shape materials and the refresh of
        rod materials. Notify rod material edits outside capture. Captured updates must
        preserve finite, nonnegative coefficients and keep externally integrated rod
        responses inactive.

        Args:
            flags: Bitmask of :class:`~newton.ModelFlags` or custom ``int`` bits
                indicating which model properties changed.
        """
        if self._integrates_rigid_bodies:
            self._notify_body_gravity_scale(flags)
        self._apply_module_options()
        dof_changed = bool(flags & (ModelFlags.JOINT_DOF_PROPERTIES | ModelFlags.JOINT_DOF_FORCE_PROPERTIES))
        joints_changed = bool(flags & ModelFlags.JOINT_PROPERTIES)
        if flags & ModelFlags.SHAPE_PROPERTIES:
            self._validate_contact_materials()
        if flags & ModelFlags.TENDON_PROPERTIES:
            self._refresh_tendon_properties()
        if flags & (ModelFlags.BODY_PROPERTIES | ModelFlags.BODY_INERTIAL_PROPERTIES):
            self._refresh_kinematic_state()
        if flags & ModelFlags.SHAPE_TYPE_AND_SOURCE:
            self._select_rigid_dat_variant_radius()
        if self._integrates_rigid_bodies and self.model.joint_count and dof_changed:
            self._validate_rod_material_axes()
            self._validate_compliant_joint_dof_materials()
        if self.model.rod_material_count and dof_changed and not self.device.is_capturing:
            self._refresh_rod_relaxation()
        if self._integrates_rigid_bodies and self.model.joint_count and (dof_changed or joints_changed):
            # Must run before _refresh_structural_k() below: that summary reads
            # joint_material_k as an input, so a stale material_k here would
            # produce a stale body_structural_k that is harder to spot.
            if dof_changed:
                self._refresh_joint_material_params()
            self._refresh_structural_k()
        if flags & (ModelFlags.JOINT_DOF_PROPERTIES | ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES):
            self._refresh_rod_rest_bend_twist_cache()
        if self._has_joint_mimics:
            if flags & ModelFlags.JOINT_PROPERTIES:
                for name in (
                    "joint_enabled",
                    "joint_X_p",
                    "joint_X_c",
                    "joint_axis",
                    "joint_mimic_joint",
                    "joint_mimic_coeffs",
                ):
                    setattr(self._joint_mimics, name, getattr(self.model, name))
                self._joint_mimics.lambda_.zero_()
            if flags & ModelFlags.JOINT_DOF_PROPERTIES:
                self._joint_mimics.joint_axis = self.model.joint_axis
            if flags & ModelFlags.BODY_INERTIAL_PROPERTIES:
                self._joint_mimics.body_com = self.model.body_com

    @override
    def _non_graphable_model_flags(self) -> int:
        flags = 0
        if self.model.tendon_count > 0:
            # The tendon refresh validates on the host and rebuilds the tendon reset state.
            flags |= ModelFlags.TENDON_PROPERTIES
        if self._integrates_rigid_bodies and self.model.joint_count > 0:
            dof_force = ModelFlags.JOINT_DOF_PROPERTIES | ModelFlags.JOINT_DOF_FORCE_PROPERTIES
            if self.rigid_compliant_alm:
                # Compliant ALM validates the joint drive and limit coefficients on the host.
                flags |= dof_force
            if self.model._has_rod_joints:  # pyright: ignore[reportPrivateUsage]
                # Rod material axes and rest bend/twist invariants are checked and computed on the host.
                flags |= dof_force | ModelFlags.JOINT_PROPERTIES | ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES
        return int(flags)

    @override
    def coupling_supports_inertial_property_refresh(self) -> bool:
        return True

    @override
    def coupling_supports_full_surface_soft_contacts(self) -> bool:
        return True

    def coupling_notify_input_state_update(
        self,
        state: State,
        flags: StateFlags | int,
        *,
        iteration_restart: bool = False,
        dt: float = 0.0,
    ) -> None:
        """Convert input body pose updates into VBD-compatible history updates.

        Also snapshots the input particle pose, which the coupling harvest hooks
        pair with the body pose history over the whole coupled entry step (all substeps).
        """
        self._apply_module_options()
        flags = int(flags)

        if (
            flags & StateFlags.PARTICLE_Q
            and dt > 0.0
            and not iteration_restart
            and state.particle_q is not None
            and self.model.particle_count > 0
        ):
            # Restarted iterations restore the same input particle pose, so they keep the pass-0 snapshot.
            wp.copy(dest=self._coupling_particle_q_prev_snapshot, src=state.particle_q)

        if (
            not (flags & StateFlags.BODY_Q)
            or state.body_q is None
            or state.body_qd is None
            or not self._integrates_rigid_bodies
        ):
            return

        if dt <= 0.0:
            # A reset distributes state before its world mask selects histories.
            if not iteration_restart:
                wp.copy(dest=self.body_q_prev, src=state.body_q)
            return

        if iteration_restart:
            # Restore the beginning-of-iteration history after a previous solve advanced it.
            wp.copy(dest=self.body_q_prev, src=self._coupling_body_q_prev_snapshot)

        wp.launch(
            _update_vbd_body_input_state_kernel,
            dim=self.model.body_count,
            inputs=[
                float(dt),
                self.model.body_flags,
                int(BodyFlags.KINEMATIC),
                self.model.body_world,
                self._rigid_pose_rebaseline_mask,
                state.body_q,
                self.body_q_prev,
                state.body_qd,
            ],
            device=self.device,
        )

        if not iteration_restart:
            # Snapshot pass-0 history so restarted iterations restore the same baseline.
            wp.copy(dest=self._coupling_body_q_prev_snapshot, src=self.body_q_prev)

    def coupling_prepare_proxy_contacts(
        self,
        state: State,
        contacts: Contacts | None,
        *,
        contacts_freshly_detected: bool = False,
    ) -> Contacts | None:
        """Update rigid history cadence for proxy contacts."""
        # Do not call super(); we can keep proxy-proxy collisions as we
        # are using a custom force harvesting hook
        self.set_rigid_history_update(bool(contacts_freshly_detected))
        return contacts

    def coupling_harvest_proxy_wrenches(
        self,
        body_local_to_proxy_global: wp.array[int],
        out_body_f: wp.array[wp.spatial_vector],
        *,
        body_qd_before: wp.array[wp.spatial_vector],
        state: State,
        state_out: State,
        contacts: Contacts | None,
        dt: float,
    ) -> None:
        """Harvest contact-only proxy-body wrenches.

        VBD deliberately does not rely on the default momentum harvest here.
        The generic proxy path filters proxy-vs-proxy and proxy-vs-static rigid
        contacts so harvested momentum only reflects coupling-relevant
        interactions. VBD relaxes that restriction because allowing some proxy
        interaction inside the destination solve can strengthen the coupled
        solve. Those extra interactions still must not feed back through the
        coupling interface, so VBD harvests explicit contact forces instead of
        inferring feedback from total proxy momentum change.
        """
        self._apply_module_options()
        if not self._integrates_rigid_bodies:
            super().coupling_harvest_proxy_wrenches(
                body_local_to_proxy_global,
                out_body_f,
                body_qd_before=body_qd_before,
                state=state,
                state_out=state_out,
                contacts=contacts,
                dt=dt,
            )
            return

        out_body_f.zero_()
        if contacts is None:
            return

        # Both pose histories span the whole coupled entry step, matching the coupled ``dt``;
        # ``particle_q_prev`` and ``body_q_prev`` cover only the last substep of a sub-stepped entry.
        body_q_prev = self._coupling_body_q_prev_snapshot

        if contacts.rigid_contact_max > 0:
            body0, body1, point0, point1, force_on_body1, rigid_contact_count = self.collect_rigid_contact_forces(
                state_out.body_q,
                body_q_prev,
                contacts,
                dt,
            )
            wp.launch(
                _harvest_vbd_proxy_wrenches_kernel,
                dim=contacts.rigid_contact_max,
                inputs=[
                    rigid_contact_count,
                    body0,
                    body1,
                    point0,
                    point1,
                    force_on_body1,
                    self._rigid_contact_pure_torque_on_body1,
                    contacts.rigid_contact_normal,
                    contacts.rigid_contact_offset0,
                    contacts.rigid_contact_offset1,
                    self.model.body_inv_mass,
                    self.model.body_flags,
                    body_local_to_proxy_global,
                    int(BodyFlags.PROXY),
                    self.model.body_com,
                    state_out.body_q,
                    out_body_f,
                ],
                device=self.device,
            )

        if (
            contacts.soft_contact_max > 0
            and self.body_particle_contact_material_ke.shape[0] >= contacts.soft_contact_max
        ):
            # Use the solve's candidate list and force law, evaluating eligibility at
            # the feedback state. Retain the same per-body capacity limit as the solve.
            wp.launch(
                _harvest_vbd_body_particle_contact_forces_on_proxy_bodies_kernel,
                dim=self.model.body_count * _NUM_CONTACT_THREADS_PER_BODY,
                inputs=[
                    float(dt),
                    body_local_to_proxy_global,
                    state_out.particle_q,
                    self._coupling_particle_q_prev_snapshot,
                    self.model.particle_radius,
                    state_out.body_q,
                    body_q_prev,
                    state_out.body_qd,
                    self.model.body_com,
                    float(self.friction_epsilon),
                    self.rigid_soft_contact_use_log_barrier,
                    self.body_particle_contact_material_ke,
                    self.body_particle_contact_material_kd,
                    self.body_particle_contact_material_mu,
                    contacts.soft_contact_count,
                    contacts.soft_contact_indices,
                    contacts.soft_contact_barycentric,
                    contacts.soft_contact_shape,
                    contacts.soft_contact_body_pos,
                    contacts.soft_contact_body_vel,
                    contacts.soft_contact_normal,
                    self.model.shape_margin,
                    self.model.shape_body,
                    self.body_particle_contact_buffer_pre_alloc,
                    self.body_particle_contact_counts,
                    self.body_particle_contact_indices,
                    _make_soft_contact_filter_data(self.model, contacts, state_out.particle_q, state_out.body_q),
                    out_body_f,
                ],
                device=self.device,
            )

    def coupling_harvest_proxy_particle_forces(
        self,
        particle_local_to_proxy_global: wp.array[int],
        out_particle_f: wp.array[wp.vec3],
        *,
        particle_qd_before: wp.array[wp.vec3],
        state: State,
        state_out: State,
        contacts: Contacts | None,
        dt: float,
    ) -> None:
        """Harvest contact-only proxy-particle forces.

        As for proxy-body harvest, this stays contact-based because VBD allows
        some proxy interaction inside the destination solve for stronger
        coupling, but those proxy-only interactions should not appear as
        feedback forces on the source side.
        """
        self._apply_module_options()
        del particle_qd_before
        out_particle_f.zero_()
        if self.model.particle_count == 0 or particle_local_to_proxy_global.shape[0] == 0:
            return

        if contacts is not None:
            contacts._assert_particle_only_soft_contacts("SolverVBD proxy-particle coupling")

        if (
            contacts is not None
            and contacts.soft_contact_max > 0
            and contacts.soft_contact_count is not None
            and contacts.soft_contact_particle is not None
            and contacts.soft_contact_shape is not None
            and self.body_particle_contact_material_ke.shape[0] >= contacts.soft_contact_max
        ):
            # Contacts are evaluated at the solved poses in ``state_out``, with histories at the
            # coupled entry step start pose, matching the coupled ``dt``.
            if self.integrate_with_external_rigid_solver:
                body_q_for_particles = state_out.body_q
                body_q_prev_for_particles = state.body_q
                body_qd_for_particles = state_out.body_qd
            else:
                body_q_for_particles = state_out.body_q
                body_q_prev_for_particles = self._coupling_body_q_prev_snapshot if self.model.body_count > 0 else None
                body_qd_for_particles = state_out.body_qd

            wp.launch(
                _harvest_vbd_proxy_particle_body_contact_forces_kernel,
                dim=contacts.soft_contact_max,
                inputs=[
                    float(dt),
                    particle_local_to_proxy_global,
                    state_out.particle_q,
                    self._coupling_particle_q_prev_snapshot,
                    self.model.particle_flags,
                    self.model.particle_inv_mass,
                    int(ParticleFlags.ACTIVE),
                    int(ParticleFlags.PROXY),
                    self.friction_epsilon,
                    self.rigid_soft_contact_use_log_barrier,
                    self.model.particle_radius,
                    contacts.soft_contact_count,
                    _make_soft_contact_filter_data(self.model, contacts, state_out.particle_q, body_q_for_particles),
                    contacts.soft_contact_particle,
                    self.body_particle_contact_material_ke,
                    self.body_particle_contact_material_kd,
                    self.body_particle_contact_material_mu,
                    self.model.shape_body,
                    self.model.body_flags,
                    self.model.body_inv_mass,
                    int(BodyFlags.PROXY),
                    body_q_for_particles,
                    body_q_prev_for_particles,
                    body_qd_for_particles,
                    self.model.body_com,
                    contacts.soft_contact_shape,
                    contacts.soft_contact_body_pos,
                    contacts.soft_contact_body_vel,
                    contacts.soft_contact_normal,
                    self.model.shape_margin,
                    out_particle_f,
                ],
                device=self.device,
            )

        if self.particle_enable_self_contact:
            wp.launch(
                _harvest_vbd_proxy_particle_self_contact_forces_kernel,
                dim=self.particle_self_contact_evaluation_kernel_launch_size,
                inputs=[
                    float(dt),
                    particle_local_to_proxy_global,
                    self._coupling_particle_q_prev_snapshot,
                    state_out.particle_q,
                    self.model.particle_flags,
                    self.model.particle_inv_mass,
                    int(ParticleFlags.ACTIVE),
                    int(ParticleFlags.PROXY),
                    self.model.tri_indices,
                    self.model.edge_indices,
                    self.trimesh_collision_info,
                    self.particle_self_contact_margin,
                    self.model.soft_contact_ke,
                    self.model.soft_contact_kd,
                    self.model.soft_contact_mu,
                    self.friction_epsilon,
                    self._self_contact_edge_edge_parallel_epsilon,
                    out_particle_f,
                ],
                device=self.device,
                max_blocks=self.model.device.sm_count,
            )

    # =====================================================
    # Initialization Helper Methods
    # =====================================================

    def _init_body_body_contact_state(self, rigid_contact_max: int) -> None:
        """Allocate body-body contact state arrays sized to the given contact buffer capacity."""
        self.body_body_contact_normal_rho = wp.zeros(rigid_contact_max, dtype=float, device=self.device)
        self.body_body_contact_material_ke = wp.zeros(rigid_contact_max, dtype=float, device=self.device)
        self.body_body_contact_material_kd = wp.zeros(rigid_contact_max, dtype=float, device=self.device)
        # Friction record per contact: (sliding, torsional, rolling).
        self.body_body_contact_material_mu = wp.zeros(rigid_contact_max, dtype=wp.vec3, device=self.device)
        self.body_body_contact_tangent_rho = wp.zeros(rigid_contact_max, dtype=wp.mat22, device=self.device)
        self.body_body_contact_torsional_rho = wp.zeros(rigid_contact_max, dtype=float, device=self.device)
        self.body_body_contact_rolling_rho = wp.zeros(rigid_contact_max, dtype=wp.mat22, device=self.device)
        self.body_body_contact_lambda = wp.zeros(rigid_contact_max, dtype=wp.vec3, device=self.device)
        self.body_body_contact_lambda_angular = wp.zeros(rigid_contact_max, dtype=wp.vec3, device=self.device)
        self.body_body_contact_C0 = wp.zeros(rigid_contact_max, dtype=wp.vec3, device=self.device)

    def _validate_contact_materials(self) -> None:
        """Validate shape materials for particle contacts and compliant rigid contacts."""
        if self.device.is_capturing or self.model.shape_count == 0:
            return
        if self.model.particle_count == 0 and not self._integrates_rigid_bodies:
            return
        attributes = ("shape_material_ke", "shape_material_kd", "shape_material_mu")
        if self._integrates_rigid_bodies:
            attributes += ("shape_material_mu_torsional", "shape_material_mu_rolling")
        for attribute in attributes:
            values = self._to_numpy(getattr(self.model, attribute), dtype=float)
            _validate_compliant_alm_material_coefficient(values, f"model.{attribute}")

    def _validate_compliant_joint_dof_materials(self) -> None:
        """Validate drive/limit coefficients consumed live by compliant ALM.

        Skip when an external rigid solver owns the bodies: VBD does not evaluate
        joint drive/limit rows in that coupling mode.
        """
        if not self._integrates_rigid_bodies or self.model.joint_count == 0:
            return
        for attribute in ("joint_target_ke", "joint_target_kd", "joint_limit_ke", "joint_limit_kd"):
            values = self._to_numpy(getattr(self.model, attribute), dtype=float)
            _validate_compliant_alm_material_coefficient(values, f"model.{attribute}")

    def _validate_rod_material_axes(self) -> None:
        """Require the duplicated transverse ROD material axes to remain isotropic."""
        if not self.model._has_rod_joints:  # pyright: ignore[reportPrivateUsage]
            return
        joint_type = self._to_numpy(self.model.joint_type, dtype=int)
        if not np.any(joint_type == JointType.ROD):
            return

        joint_qd_start = self._to_numpy(self.model.joint_qd_start, dtype=int)
        joint_dof_dim = self._to_numpy(self.model.joint_dof_dim, dtype=int)
        joint_target_ke = self._to_numpy(self.model.joint_target_ke, dtype=float)
        joint_target_kd = self._to_numpy(self.model.joint_target_kd, dtype=float)
        for joint in np.flatnonzero(joint_type == JointType.ROD):
            dof_start = int(joint_qd_start[joint])
            linear_count = int(joint_dof_dim[joint, 0])
            angular_count = int(joint_dof_dim[joint, 1])
            angular_dof = dof_start + linear_count
            if linear_count != 3 or angular_count != 3:
                raise RuntimeError(
                    "SolverVBD requires JointType.ROD to have three linear and three angular DOFs; "
                    f"joint {joint} has dimensions {(linear_count, angular_count)}."
                )
            if (
                joint_target_ke[dof_start] != joint_target_ke[dof_start + 1]
                or joint_target_kd[dof_start] != joint_target_kd[dof_start + 1]
                or joint_target_ke[angular_dof] != joint_target_ke[angular_dof + 1]
                or joint_target_kd[angular_dof] != joint_target_kd[angular_dof + 1]
            ):
                raise ValueError(
                    "SolverVBD requires isotropic ROD shear and bend coefficients about the local +Z "
                    f"material tangent; X and Y stiffness/damping entries differ for joint {joint}."
                )

    def _init_body_particle_contact_state(self, soft_contact_max: int) -> None:
        """Allocate body-particle material arrays sized to the given soft contact capacity."""
        self.body_particle_contact_material_ke = wp.zeros(soft_contact_max, dtype=float, device=self.device)
        self.body_particle_contact_material_kd = wp.zeros(soft_contact_max, dtype=float, device=self.device)
        self.body_particle_contact_material_mu = wp.zeros(soft_contact_max, dtype=float, device=self.device)
        self._particle_contact_next = wp.empty(3 * soft_contact_max, dtype=wp.int32, device=self.device)
        self._particle_contact_adjacency_initialized = False
        self._particle_contact_worker_count = _particle_contact_scatter_worker_count(
            soft_contact_max, self.model.particle_count, self.device
        )

    def _init_rigid_contact_warmstart(self, rigid_contact_max: int) -> None:
        """Allocate fresh contact-history buffers."""
        cap = rigid_contact_max
        self._prev_contact_lambda = wp.zeros(cap, dtype=wp.vec3, device=self.device)
        self._prev_contact_lambda_angular = wp.zeros(cap, dtype=wp.vec3, device=self.device)
        self._prev_contact_normal = wp.zeros(cap, dtype=wp.vec3, device=self.device)
        # Fresh history holds no contact set, so every contact starts cold.
        self._prev_contact_frame = wp.full(2, CONTACT_HISTORY_NO_BUFFER, dtype=wp.int32, device=self.device)

    def _contact_history_buffer_id(self, contacts: Contacts) -> int:
        """Return the positive id rigid contact history uses for a contact buffer.

        Ids are never reused, so a replaced buffer cannot alias the snapshotted set.
        """
        buffer_id = self._contact_history_buffer_ids.get(contacts)
        if buffer_id is None:
            self._last_contact_history_buffer_id += 1
            buffer_id = self._last_contact_history_buffer_id
            self._contact_history_buffer_ids[contacts] = buffer_id
        return buffer_id

    def _raise_if_capturing_resize(self, name: str, current: int, required: int) -> None:
        if self.device.is_capturing and not is_graph_capture_allocation_enabled(self.device):
            raise RuntimeError(
                f"SolverVBD {name} buffer needs to grow from {current} to {required} "
                "during graph capture, but allocation during capture is not enabled on this device. "
                "Run one uncaptured step (or force-collection pass) before capture so the contact "
                "buffers are sized for the scene, or enable Warp's stream-ordered memory pool on this device. "
                "Rigid buffers can also be pre-sized by constructing CollisionPipeline before SolverVBD, "
                "which publishes model.rigid_contact_max; there is no equivalent for body-particle contacts."
            )

    def _refresh_rod_rest_bend_twist_cache(self) -> None:
        """Recompute Rod bend/twist rest invariants from Model rest coordinates."""
        # The cache is only allocated when SolverVBD integrates the rigid system
        # (see _init_rigid_system); skip when bodies are handled externally.
        if not self._integrates_rigid_bodies or self.model.joint_count == 0:
            return

        if not self.model._has_rod_joints:  # pyright: ignore[reportPrivateUsage]
            return
        joint_type_np = self._to_numpy(self.model.joint_type, dtype=np.int32)
        if not np.any(joint_type_np == int(JointType.ROD)):
            return

        wp.launch(
            kernel=init_rod_rest_bend_twist,
            dim=self.model.joint_count,
            inputs=[
                self.model.joint_type,
                self.model.joint_q_start,
                self.model.joint_rest_q,
            ],
            outputs=[
                self.joint_rod_rest_kb_local,
                self.joint_rod_rest_twist,
            ],
            device=self.device,
        )

    @staticmethod
    def _to_numpy(arr, dtype=None):
        """Transfer a Warp array to CPU and return as numpy, optionally casting dtype."""
        cpu = arr.to("cpu")
        result = cpu.numpy() if hasattr(cpu, "numpy") else np.asarray(cpu)
        return result if dtype is None else result.astype(dtype, copy=False)

    def _rod_material_bindings(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Read the bound joint indices and their material IDs once per material update."""
        model = self.model
        if not model.rod_material_count or not model.joint_count:
            return None
        indices = self._to_numpy(model.joint_rod_material)
        if np.any(indices < -1) or np.any(indices >= model.rod_material_count):
            raise ValueError("joint_rod_material must be -1 or refer to an existing rod material.")
        joints = np.flatnonzero(indices >= 0)
        if not joints.size:
            return None
        if np.any(self._to_numpy(model.joint_type)[joints] != JointType.ROD):
            raise ValueError("Only rod joints can reference a rod material.")
        return joints, indices[joints]

    def _rod_relaxation_values(self) -> np.ndarray | None:
        """Return each joint's validated branch rows ``(tau, bend, twist, stretch stiffness)``.

        Each stiffness ratio scales its mode's equilibrium stiffness.
        Returns ``None`` when no rod joint has an active branch or no joint references a rod material.
        An active branch is an error when an external solver integrates the rigid bodies.
        """
        model = self.model
        if not model.rod_material_count:
            return None
        attributes = getattr(model, "vbd", None)
        registered = [hasattr(attributes, name) for name in _ROD_MATERIAL_RELAXATION_FIELDS]
        if not any(registered):
            return None
        if not all(registered):
            raise ValueError(
                "Call SolverVBD.register_custom_attributes(builder) before adding rod relaxation materials."
            )
        bindings = self._rod_material_bindings()
        if bindings is None:
            return None
        bound, indices = bindings
        fields = _ROD_MATERIAL_RELAXATION_FIELDS
        table = np.stack([self._to_numpy(getattr(attributes, name)) for name in fields], axis=1)
        for column, name in enumerate(fields):
            if not np.all(np.isfinite(table[:, column])) or np.any(table[:, column] < 0.0):
                raise ValueError(f"model.vbd.{name} values must be finite and >= 0.")
        active = (table[:, :1] > 0.0) & (table[:, 1:] > 0.0)
        if not active.any(axis=(1, 2))[indices].any():
            return None
        material = table[indices]
        tau = material[:, 0]
        ratios = material[:, 1:]
        active = active[indices]
        dof = self._to_numpy(model.joint_qd_start)[: model.joint_count][bound]
        equilibrium = self._to_numpy(model.joint_target_ke, dtype=np.float64)
        if not self._integrates_rigid_bodies:
            for row, mode in enumerate(("bend", "twist", "stretch")):
                if _rod_material_response_active(equilibrium, dof, mode, np.any(active[:, row], axis=1)):
                    raise ValueError("Rod relaxation requires SolverVBD to integrate the rigid bodies.")
            return None
        # VBD requires isotropic bending, so X represents both bend axes.
        authored = np.stack([equilibrium[dof + 3], equilibrium[dof + 5], equilibrium[dof + 2]], axis=1)
        stiffness = np.where(active, ratios * authored[:, :, None], 0.0)
        _validate_compliant_alm_material_coefficient(stiffness, "Rod relaxation branch stiffness")
        packed = stiffness.astype(np.float32)
        if np.any((stiffness > 0.0) & (packed == 0.0)):
            raise ValueError("Rod relaxation branch stiffness is too small for float32.")
        if not np.any(packed):
            return None
        # CUDA fast math flushes subnormal reciprocals to zero in the body solve.
        # This bound also keeps the sum of the three angular stiffnesses finite.
        branch_sum = np.sum(packed, axis=2, dtype=np.float64)
        max_stiffness = 1.0 / float(np.finfo(np.float32).tiny)
        if np.any((branch_sum > 0.0) & (authored + branch_sum > max_stiffness)):
            raise ValueError(
                f"Rod relaxation instantaneous stiffness must not exceed {max_stiffness:g} "
                "to keep its reciprocal normal in float32."
            )
        values = np.zeros((model.joint_count, 4, 4), dtype=np.float32)
        values[bound, :, 0] = tau
        values[bound, :, 1:] = packed.transpose(0, 2, 1)
        return values

    def _refresh_rod_relaxation(self) -> None:
        """Copy edited relaxation parameters into the existing buffer so captured graphs stay valid."""
        relaxation = self._rod_relaxation_values()
        if self._enable_rod_visco:
            # No active branch keeps the buffer, with zero gains.
            if relaxation is None:
                self._joint_visco.zero_()
            else:
                self._joint_visco.assign(relaxation)
        elif relaxation is not None:
            if not self._has_rod_visco_history:
                raise ValueError(_ROD_HISTORY_NOT_RESERVED)
            raise ValueError(
                "Enabling rod relaxation requires a new SolverVBD. To start relaxed, call "
                "reset_relaxation_history(state, world_mask=...) for the newly active worlds."
            )

    def _validate_rod_relaxation_state(self, state: State) -> None:
        """Validate the two per-joint arrays before stepping or resetting the state."""
        vbd = getattr(state, "vbd", None)
        for name, dtype in (("relaxation_history", wp.mat44d), ("relaxation_twist_reference", wp.float32)):
            array = getattr(vbd, name, None)
            if (
                not isinstance(array, wp.array)
                or array.dtype != dtype
                or array.shape != (self.model.joint_count,)
                or array.device != self.device
            ):
                raise ValueError(
                    f"state.vbd.{name} must be a Warp array matching this model's shape, dtype, and device; "
                    "use model.state()."
                )

    def _init_joint_constraint_layout(self) -> np.ndarray:
        """Initialize VBD-owned joint constraint indexing.

        VBD indexes structural material coefficients and compliant-ALM rho:
          - ROD:   4 scalars (stretch, shear, bend, twist)
          - BALL:  1 scalar (isotropic linear anchor-coincidence)
          - FIXED: 2 scalars (isotropic linear + isotropic angular)
          - REVOLUTE:  2 scalars (isotropic linear + 2-DOF perpendicular angular)
          - PRISMATIC: 2 scalars (2-DOF perpendicular linear + isotropic angular)
          - D6:   2 scalars (projected linear + projected angular)
          - FREE:  0 scalars (not a constraint)

        Drive and limit state is stored separately per DOF.

        Any other joint type will raise NotImplementedError.

        Returns:
            Host constraint dimensions for adjacency construction without a device round trip.
        """
        n_j = self.model.joint_count
        with wp.ScopedDevice("cpu"):
            jt = self._to_numpy(self.model.joint_type, dtype=int)
            jdof_dim = self._to_numpy(self.model.joint_dof_dim, dtype=int)

            dim_np = np.zeros((n_j,), dtype=np.int32)
            for j in range(n_j):
                if jt[j] == JointType.ROD:
                    lin_count = int(jdof_dim[j, 0])
                    ang_count = int(jdof_dim[j, 1])
                    if lin_count != 3 or ang_count != 3:
                        raise RuntimeError(
                            "SolverVBD rigid joints: JointType.ROD requires three linear and three angular "
                            "DOF entries emitted by the rod builder APIs "
                            f"(got linear={lin_count}, angular={ang_count}) "
                            f"for joint {j}."
                        )
                    dim_np[j] = 4
                elif jt[j] == JointType.BALL:
                    dim_np[j] = 1
                elif jt[j] == JointType.FIXED:
                    dim_np[j] = 2
                elif jt[j] == JointType.REVOLUTE:
                    dim_np[j] = 2
                elif jt[j] == JointType.PRISMATIC:
                    dim_np[j] = 2
                elif jt[j] == JointType.D6:
                    dim_np[j] = 2
                else:
                    if jt[j] != JointType.FREE:
                        raise NotImplementedError(
                            f"SolverVBD rigid joints: JointType.{JointType(jt[j]).name} is not implemented yet "
                            "(only ROD, BALL, FIXED, REVOLUTE, PRISMATIC, and D6 are supported)."
                        )
                    dim_np[j] = 0

            start_np = np.zeros((n_j,), dtype=np.int32)
            c = 0
            for j in range(n_j):
                start_np[j] = np.int32(c)
                c += int(dim_np[j])

            self.joint_constraint_count = int(c)
            self.joint_constraint_dim = wp.array(dim_np, dtype=wp.int32, device=self.device)
            self.joint_constraint_start = wp.array(start_np, dtype=wp.int32, device=self.device)
        return dim_np

    def _init_joint_materials(self):
        """Build joint material stiffness, ALM metrics, and damping on the solver device."""
        if (
            not hasattr(self, "joint_constraint_start")
            or not hasattr(self, "joint_constraint_dim")
            or not hasattr(self, "joint_constraint_count")
        ):
            raise RuntimeError(
                "SolverVBD joint constraint layout is not initialized. "
                "Call SolverVBD._init_joint_constraint_layout() before _init_joint_materials()."
            )

        if self.joint_constraint_count < 0:
            raise RuntimeError(
                f"SolverVBD joint constraint layout is invalid: joint_constraint_count={self.joint_constraint_count!r}"
            )

        constraint_count = self.joint_constraint_count

        with wp.ScopedDevice("cpu"):
            joint_material_k_np = np.zeros((constraint_count,), dtype=float)
            joint_rho_np = np.zeros((constraint_count,), dtype=float)
            joint_kd_np = np.zeros((constraint_count,), dtype=float)

            jt = self._to_numpy(self.model.joint_type, dtype=int)
            jdofs = self._to_numpy(self.model.joint_qd_start, dtype=int)
            jtarget_ke = self._to_numpy(self.model.joint_target_ke, dtype=float)
            jtarget_kd = self._to_numpy(self.model.joint_target_kd, dtype=float)
            jdof_dim = self._to_numpy(self.model.joint_dof_dim, dtype=int)
            jc_start = self._to_numpy(self.joint_constraint_start, dtype=np.int32)

            structural_linear_ke = self.rigid_joint_linear_ke
            structural_angular_ke = self.rigid_joint_angular_ke

            n_j = self.model.joint_count
            for j in range(n_j):
                if jt[j] == JointType.ROD:
                    c0 = int(jc_start[j])
                    dof0 = int(jdofs[j])
                    linear_count = int(jdof_dim[j, 0])
                    angular_count = int(jdof_dim[j, 1])
                    angular_dof = dof0 + linear_count
                    dof_end = angular_dof + angular_count
                    if (
                        dof0 < 0
                        or linear_count != 3
                        or angular_count != 3
                        or dof_end > len(jtarget_ke)
                        or dof_end > len(jtarget_kd)
                    ):
                        raise RuntimeError(
                            "SolverVBD _init_joint_materials: JointType.ROD requires three linear and three "
                            "angular DOF entries in model.joint_target_ke/kd. "
                            f"Got joint_index={j}, joint_qd_start={dof0}, "
                            f"len(joint_target_ke)={len(jtarget_ke)}, len(joint_target_kd)={len(jtarget_kd)}."
                        )
                    if (
                        jtarget_ke[dof0] != jtarget_ke[dof0 + 1]
                        or jtarget_kd[dof0] != jtarget_kd[dof0 + 1]
                        or jtarget_ke[angular_dof] != jtarget_ke[angular_dof + 1]
                        or jtarget_kd[angular_dof] != jtarget_kd[angular_dof + 1]
                    ):
                        raise ValueError(
                            "SolverVBD requires isotropic ROD shear and bend coefficients about the local +Z "
                            f"material tangent; X and Y stiffness/damping entries differ for joint {j}."
                        )
                    stretch_slot = c0
                    shear_slot = c0 + 1
                    bend_slot = c0 + 2
                    twist_slot = c0 + 3

                    # Rod anchors use local +Z as the material tangent, so Z carries
                    # stretch/twist. Shear and bend are isotropic about that tangent,
                    # so the validated X entry represents both transverse axes.
                    shear_dof = dof0
                    stretch_dof = dof0 + 2
                    bend_dof = angular_dof
                    twist_dof = angular_dof + 2

                    ke_stretch = jtarget_ke[stretch_dof]
                    ke_shear = jtarget_ke[shear_dof]
                    ke_bend = jtarget_ke[bend_dof]
                    ke_twist = jtarget_ke[twist_dof]

                    joint_material_k_np[stretch_slot] = ke_stretch
                    joint_material_k_np[shear_slot] = ke_shear
                    joint_material_k_np[bend_slot] = ke_bend
                    joint_material_k_np[twist_slot] = ke_twist

                    joint_kd_np[stretch_slot] = jtarget_kd[stretch_dof]
                    joint_kd_np[shear_slot] = jtarget_kd[shear_dof]
                    joint_kd_np[bend_slot] = jtarget_kd[bend_dof]
                    joint_kd_np[twist_slot] = jtarget_kd[twist_dof]
                elif jt[j] == JointType.BALL:
                    c0 = int(jc_start[j])
                    joint_material_k_np[c0] = structural_linear_ke
                    joint_kd_np[c0] = self.rigid_joint_linear_kd
                elif jt[j] in (JointType.FIXED, JointType.REVOLUTE, JointType.PRISMATIC):
                    c0 = int(jc_start[j])
                    joint_material_k_np[c0 + 0] = structural_linear_ke
                    joint_kd_np[c0 + 0] = self.rigid_joint_linear_kd
                    joint_material_k_np[c0 + 1] = structural_angular_ke
                    joint_kd_np[c0 + 1] = self.rigid_joint_angular_kd
                elif jt[j] == JointType.D6:
                    c0 = int(jc_start[j])
                    lc = int(jdof_dim[j, 0])
                    ac = int(jdof_dim[j, 1])
                    if lc < 3:
                        joint_material_k_np[c0 + 0] = structural_linear_ke
                        joint_kd_np[c0 + 0] = self.rigid_joint_linear_kd
                    if ac < 3:
                        joint_material_k_np[c0 + 1] = structural_angular_ke
                        joint_kd_np[c0 + 1] = self.rigid_joint_angular_kd

            material_k = wp.array(joint_material_k_np, dtype=float, device=self.device)
            rho = wp.array(joint_rho_np, dtype=float, device=self.device)
            kd = wp.array(joint_kd_np, dtype=float, device=self.device)
            return material_k, rho, kd

    def _init_structural_k(self) -> None:
        """Initialize the per-body structural stiffness summary from joint state.

        ``body_structural_k[b]`` is the max enabled linear-joint stiffness
        anchored on body ``b`` (rod joints use ``max(stretch, shear)``). Contact
        conditioning augments each dynamic endpoint's inertial scale with its
        own summary before combining endpoints.
        Direction- and chain-blind by design: it bounds neighborhood stiffness to
        condition rho and never enters a force law.
        Topology and the non-rod structural constants are construction-time state. The summary
        is refreshed in place after a notified joint-enable change, and after a
        ``JOINT_DOF_PROPERTIES`` change to rod stretch/shear stiffness, which feeds it.
        """
        self.body_structural_k = wp.empty(self.model.body_count, dtype=float, device=self.device)
        self._refresh_structural_k()

    def _refresh_structural_k(self) -> None:
        """Refresh the structural summary in place, without reallocating it.

        Depends on joint-enable flags and on rod stretch/shear ``joint_material_k``, so it is
        rerun for both ``JOINT_PROPERTIES`` and ``JOINT_DOF_PROPERTIES``.
        """
        self.body_structural_k.zero_()
        if self.model.joint_count == 0:
            return
        wp.launch(
            kernel=refresh_body_structural_k,
            dim=self.model.joint_count,
            inputs=[
                self.model.joint_type,
                self.model.joint_enabled,
                self.model.joint_parent,
                self.model.joint_child,
                self.joint_constraint_start,
                self.joint_constraint_dim,
                self.joint_material_k,
            ],
            outputs=[self.body_structural_k],
            device=self.device,
        )

    def _refresh_joint_material_params(self) -> None:
        """Refresh cached Rod material stiffness and damping after model changes.

        Non-Rod structural stiffness comes from the solver-wide constants.
        Drive/limit coefficients are read live during the solve.
        """
        if self.model.joint_count == 0:
            return
        wp.launch(
            kernel=refresh_joint_material_params,
            dim=self.model.joint_count,
            inputs=[
                self.model.joint_type,
                self.model.joint_qd_start,
                self.joint_constraint_start,
                self.model.joint_target_ke,
                self.model.joint_target_kd,
            ],
            outputs=[
                self.joint_material_k,
                self.joint_penalty_kd,
            ],
            device=self.device,
        )

    def _init_joint_rest_angle(self):
        """Compute per-DOF rest-pose joint angles from ``model.joint_q``.

        VBD computes angular joint angles via ``kappa`` (rotation vector relative to
        the rest pose stored in ``model.body_q``). After ``eval_fk(model, ..., model)``,
        the rest pose encodes the initial joint configuration, so ``kappa = 0`` at the
        initial angles. Drive targets and limits, however, are specified in absolute
        joint coordinates. This array stores the rest-pose angle offset per DOF so that
        ``theta_abs = theta + joint_rest_angle[dof_idx]`` converts rest-relative
        ``theta`` back to absolute coordinates for drive/limit comparison.

        REVOLUTE joints and D6 joints with exactly one angular DOF additionally
        select the equivalent absolute angle nearest ``joint_angle_prev``.
        D6 joints with multiple angular DOFs measure absolute coordinates and need no offset.

        Only angular DOFs of REVOLUTE and D6 joints need nonzero entries. Linear DOFs
        (PRISMATIC, D6 linear) use absolute geometric measurements (``d_along``) and
        are unaffected - their entries are left at 0.
        """
        dof_count = self.model.joint_dof_count
        rest_angle_np = np.zeros(dof_count, dtype=float)

        with wp.ScopedDevice("cpu"):
            jt = self._to_numpy(self.model.joint_type, dtype=int)
            jq = self._to_numpy(self.model.joint_q, dtype=float)
            jq_start = self._to_numpy(self.model.joint_q_start, dtype=int)
            jqd_start = self._to_numpy(self.model.joint_qd_start, dtype=int)
            jdof_dim = self._to_numpy(self.model.joint_dof_dim, dtype=int)

            for j in range(self.model.joint_count):
                if jt[j] == JointType.REVOLUTE:
                    q_start = int(jq_start[j])
                    qd_start = int(jqd_start[j])
                    rest_angle_np[qd_start] = float(jq[q_start])
                elif jt[j] == JointType.D6:
                    q_start = int(jq_start[j])
                    qd_start = int(jqd_start[j])
                    lin_count = int(jdof_dim[j, 0])
                    ang_count = int(jdof_dim[j, 1])
                    if ang_count == 1:
                        rest_angle_np[qd_start + lin_count] = float(jq[q_start + lin_count])

        return wp.array(rest_angle_np, dtype=float, device=self.device)

    @override
    @classmethod
    def register_custom_attributes(cls, builder: ModelBuilder) -> None:
        """Register SolverVBD custom Model and State attributes.

        Currently registers:
          - ``vbd:max_solver_iterations`` for ``NewtonSceneAPI.newton:maxSolverIterations``.
          - ``vbd:rigid_contact_history``, ``vbd:rigid_joint_linear_ke``, ``vbd:rigid_joint_angular_ke``,
            ``vbd:rigid_joint_linear_kd`` and ``vbd:rigid_joint_angular_kd`` for the ``NewtonVbdSceneAPI``
            solver settings, authored in USD as ``newton:vbd:rigid:contactHistory``,
            ``newton:vbd:rigid:jointLinearStiffness``, ``...jointAngularStiffness``,
            ``...jointLinearDamping`` and ``...jointAngularDamping``. ``SolverVBD`` uses them as
            defaults: explicit constructor argument > ``model.vbd.*`` > built-in default. Scene-authored
            stiffness and damping must be finite and non-negative.
          - ``vbd:dahl_eps_max`` and ``vbd:dahl_tau`` for optional rod angular Dahl friction
          - ``vbd:relaxation_history`` and ``vbd:relaxation_twist_reference``, per-joint
            State allocated when a bound rod material enables a relaxation branch.
            Register before importing to ignore authored history. Set per-joint initial values
            on the finalized model's history templates before creating States.
          - ``vbd:tri_membrane_yield_strain`` for the dimensionless Euclidean log-strain yield threshold
            per triangle (``+inf`` disables plasticity, the default).
          - ``vbd:tri_membrane_plastic_stretch_bounds`` for optional cumulative principal stretch bounds
            per triangle (dimensionless, default ``(0, +inf)``). Bounds must contain unit stretch.
          - ``vbd:tri_membrane_plastic_metric`` on State, storing ``(Cxx, Cxy, Cyy)`` in the initial
            material frame. Initialized to identity and updated only after the vertex solve.
          - ``vbd:edge_bending_yield_angle`` [rad] on Model, default infinity
          - ``vbd:edge_plastic_angle`` [rad] on State, default zero

        .. experimental::
            Membrane plasticity attributes may change. The solver fixes membrane activation,
            yield strains, and stretch bounds at construction. Rebuild it after editing these
            model arrays. Stretch bounds apply to candidate updates. Rebuilding leaves
            existing history unchanged. Before reusing a state, ensure its principal
            plastic stretches satisfy the new bounds on each active triangle.
            Otherwise, start with a fresh state or reset particle positions and active
            plastic histories with ``StateFlags.PARTICLE_Q``. The history update does
            not support differentiation.

        In the ``vbd`` namespace, USD uses the names listed above for solver
        settings and ``newton:vbd:<attr>`` for Dahl inputs on joint prims.
        Relaxation history is runtime State and is ignored on import.

        Dahl rod friction is enabled per joint only where both
        ``model.vbd.dahl_eps_max`` and ``model.vbd.dahl_tau`` are authored
        positive; the attributes default to zero. The solver skips Dahl friction
        entirely when no joint enables it at construction, so reconstruct the
        solver after making them positive.

        Finite, nonnegative yield angles [rad] enable perfectly plastic bending per
        interior edge. Zero gives no springback. The default ``+inf`` uses the original
        elastic angle difference and ignores stored creases. Finite angles wrap the
        difference relative to the creased rest angle. A finite threshold of at least
        π retains the crease without further yielding. Negative and NaN values are invalid.
        Rebuild the solver and recapture CUDA graphs after editing yield angles.
        Bending plasticity does not support automatic differentiation.

        Register before calling :meth:`~newton.ModelBuilder.add_rod_material` or importing USD
        to use experimental rod relaxation. On each material, ``vbd:rod_material_relaxation_time``
        gives four branch times in seconds. ``vbd:rod_material_bend_relaxation_ratio``,
        ``vbd:rod_material_twist_relaxation_ratio`` and ``vbd:rod_material_stretch_relaxation_ratio``
        give each branch's added stiffness relative to that mode's equilibrium stiffness.
        Each input takes four finite, nonnegative float32 values. Positive values must not
        round to zero. A zero time disables a branch. A zero ratio disables it for that mode.
        Apply material and binding edits with
        ``notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)``.
        See :ref:`vbd-cable-relaxation` for the history layout, initialization and twist limits.

        Args:
            builder: Model builder to register attributes on.
        """
        history_fields = {"relaxation_history": wp.mat44d, "relaxation_twist_reference": wp.float32}
        for name in (*history_fields, *_ROD_MATERIAL_RELAXATION_FIELDS):
            existing = builder.custom_attributes.get(f"vbd:{name}")
            if existing is not None and not isinstance(existing, _RodRelaxationAttribute):
                raise ValueError(f"Custom attribute '{existing.key}' is reserved for VBD rod relaxation.")
        for name, dtype in history_fields.items():
            attribute = _RodRelaxationAttribute(
                name=name,
                namespace="vbd",
                dtype=dtype,
                frequency=Model.AttributeFrequency.JOINT,
                assignment=Model.AttributeAssignment.STATE,
                usd_value_transformer=_ignore_imported_rod_history,
                urdf_value_transformer=_ignore_imported_rod_history,
                mjcf_value_transformer=_ignore_imported_rod_history,
            )
            builder.add_custom_attribute(attribute)
            builder._add_custom_attribute_model_finalizer(attribute.key, _finalize_rod_history)

        for name, usd_name in _ROD_MATERIAL_RELAXATION_FIELDS.items():
            builder.add_custom_attribute(
                _RodRelaxationAttribute(
                    name=name,
                    namespace="vbd",
                    dtype=wp.vec4,
                    frequency=Model.AttributeFrequency.ROD_MATERIAL,
                    assignment=Model.AttributeAssignment.MODEL,
                    default=wp.vec4(0.0),
                    notify_flags=ModelFlags.JOINT_DOF_FORCE_PROPERTIES,
                    usd_attribute_name=usd_name,
                    usd_value_transformer=_read_rod_relaxation,
                )
            )

        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="max_solver_iterations",
                frequency=Model.AttributeFrequency.ONCE,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=-1,
                namespace="vbd",
                usd_attribute_name="newton:maxSolverIterations",
            )
        )

        for name, (dtype, default, usd_attribute_name) in _SCENE_ATTRIBUTES.items():
            builder.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name=name,
                    frequency=Model.AttributeFrequency.ONCE,
                    assignment=Model.AttributeAssignment.MODEL,
                    dtype=dtype,
                    default=default,
                    namespace="vbd",
                    usd_attribute_name=usd_attribute_name,
                )
            )

        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="edge_bending_yield_angle",
                frequency=Model.AttributeFrequency.EDGE,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=float("inf"),
                namespace="vbd",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="edge_plastic_angle",
                frequency=Model.AttributeFrequency.EDGE,
                assignment=Model.AttributeAssignment.STATE,
                dtype=wp.float32,
                default=0.0,
                namespace="vbd",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="dahl_eps_max",
                frequency=Model.AttributeFrequency.JOINT,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="vbd",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="dahl_tau",
                frequency=Model.AttributeFrequency.JOINT,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="vbd",
            )
        )

        for name, dtype, default in (
            ("tri_membrane_yield_strain", wp.float32, np.inf),
            ("tri_membrane_plastic_stretch_bounds", wp.vec2, wp.vec2(0.0, np.inf)),
        ):
            builder.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name=name,
                    namespace="vbd",
                    frequency=Model.AttributeFrequency.TRIANGLE,
                    dtype=dtype,
                    default=default,
                )
            )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tri_membrane_plastic_metric",
                namespace="vbd",
                frequency=Model.AttributeFrequency.TRIANGLE,
                assignment=Model.AttributeAssignment.STATE,
                dtype=wp.vec3,
                default=membrane_plasticity.METRIC_IDENTITY,
            )
        )

    def _init_membrane_plasticity(self) -> None:
        self._membrane_plasticity_enabled = False
        self._effective_tri_poses = None
        model = self.model
        attrs = getattr(model, "vbd", None)
        thresholds = getattr(attrs, "tri_membrane_yield_strain", None)
        if model.tri_count == 0 or thresholds is None:
            return

        values = thresholds.numpy()
        if not np.all(values >= 0.0):
            raise ValueError("VBD membrane yield strains must be nonnegative or +inf.")
        bounds = attrs.tri_membrane_plastic_stretch_bounds
        lower, upper = bounds.numpy().T
        if not np.all((lower >= 0.0) & (lower <= 1.0) & (upper >= 1.0)):
            raise ValueError("VBD membrane plastic stretch bounds must be nonnegative and contain unit stretch.")
        active = np.isfinite(values)
        if not np.any(active):
            return
        split = getattr(model, "_triangle_state_split", None)
        if split is not None and split.size:
            yielding = split[active[split]]
            if yielding.size:
                raise ValueError(
                    f"VBD membrane plasticity: triangle {yielding[0]} spans multiple solver entries. "
                    "Assign its particles to one entry or set the yield strain to infinity."
                )
        # Proxies read the plastic reference, but only the owner runs the energy check on updates.
        self._membrane_owned = getattr(model, "_triangle_state_owned", None)
        updating = active if self._membrane_owned is None else active & self._membrane_owned.numpy()
        material = model.tri_materials.numpy()[updating, :2]
        bulk = material[:, 0] + material[:, 1]
        if not np.all(np.isfinite(material) & (material >= 0.0)) or not np.all(np.isfinite(bulk) & (bulk > 0.0)):
            raise ValueError(
                "VBD membrane plasticity requires finite, nonnegative stiffnesses and positive bulk stiffness."
            )
        if model.requires_grad:
            raise ValueError("VBD membrane plasticity does not support differentiation.")

        reset_worlds = getattr(model, "_triangle_state_worlds", None)
        if reset_worlds is None:
            reset_worlds = mesh_reset_worlds(model.tri_indices, model.particle_world)
        self._membrane_world, conflicts = reset_worlds
        yielding = conflicts[active[conflicts]]
        if yielding.size:
            raise ValueError(f"VBD membrane plasticity: triangle {yielding[0]} spans multiple local worlds.")

        self._membrane_plasticity_enabled = True
        self._membrane_thresholds = wp.clone(thresholds)
        self._membrane_bounds = wp.clone(bounds)
        self._effective_tri_poses = wp.empty_like(model.tri_poses)
        self._membrane_plasticity_status = wp.empty(model.tri_count, dtype=int, device=self.device)

    def _init_bending_plasticity(self) -> None:
        model = self.model
        self._bending_plasticity_enabled = False
        self._effective_edge_rest_angles = None
        self._bending_yield_angles = None
        angles = getattr(getattr(model, "vbd", None), "edge_bending_yield_angle", None)
        if model.edge_count == 0 or angles is None:
            return

        values = angles.numpy()
        if not np.all(values >= 0.0):
            raise ValueError("model.vbd.edge_bending_yield_angle must contain nonnegative angles or infinity")
        active = np.isfinite(values)
        if not np.any(active):
            return
        # Boundary edges have no dihedral angle, even with a uniform mesh threshold.
        edges = model.edge_indices.numpy()
        active &= (edges[:, :2] >= 0).all(axis=1)
        split = getattr(model, "_edge_state_split", None)
        if split is not None and split.size:
            yielding = split[active[split]]
            if yielding.size:
                raise ValueError(
                    f"VBD bending plasticity: hinge {yielding[0]} spans multiple solver entries. "
                    "Assign its particles to one entry or set the yield angle to infinity."
                )
        self._bending_owned = getattr(model, "_edge_state_owned", None)
        if self._bending_owned is not None:
            # A proxy vertex feels the owner's creased rest angle without owning the history.
            unowned = active & ~self._bending_owned.numpy()
            if np.any(unowned):
                proxy = (model.particle_flags.numpy() & int(ParticleFlags.PROXY)) != 0
                active[unowned] = proxy[edges[unowned]].any(axis=1)
        if not np.any(active):
            return
        if model.requires_grad:
            raise ValueError("VBD bending plasticity does not support automatic differentiation")
        reset_worlds = getattr(model, "_edge_state_worlds", None)
        if reset_worlds is None:
            reset_worlds = mesh_reset_worlds(model.edge_indices, model.particle_world)
        self._bending_world, conflicts = reset_worlds
        yielding = conflicts[active[conflicts]]
        if yielding.size:
            raise ValueError(f"VBD bending plasticity: hinge {yielding[0]} spans multiple local worlds.")

        self._bending_plasticity_enabled = True
        self._bending_yield_angles = wp.array(np.where(active, values, np.inf), dtype=wp.float32, device=self.device)
        self._effective_edge_rest_angles = wp.empty_like(model.edge_rest_angle)

    # The coupler must check parent positions and active histories before copying them into local states.
    _coupling_mesh_state_requires_no_grad = True

    @property
    def _coupling_mesh_state_attributes(self) -> tuple[str, ...]:
        """Identify the element histories this solver reads, including read-only proxy rows."""
        names = []
        if self._membrane_plasticity_enabled:
            names.append("vbd:tri_membrane_plastic_metric")
        if self._bending_plasticity_enabled:
            names.append("vbd:edge_plastic_angle")
        return tuple(names)

    @property
    def _particle_tri_poses(self) -> wp.array:
        return self._effective_tri_poses if self._membrane_plasticity_enabled else self.model.tri_poses

    @property
    def _edge_rest_angles(self) -> wp.array:
        return self._effective_edge_rest_angles if self._bending_plasticity_enabled else self.model.edge_rest_angle

    def _membrane_metric(self, state: State) -> wp.array:
        metric = getattr(getattr(state, "vbd", None), "tri_membrane_plastic_metric", None)
        if metric is None or metric.shape != (self.model.tri_count,) or metric.dtype != wp.vec3:
            raise ValueError("VBD membrane plasticity requires State history from the solver model.")
        if metric.device != self.device:
            raise ValueError("VBD membrane plastic history must be on the solver device.")
        if metric.requires_grad or (state.particle_q is not None and state.particle_q.requires_grad):
            raise ValueError("VBD membrane plasticity does not support differentiation.")
        return metric

    # =====================================================
    # Adjacency Building Methods
    # =====================================================

    def _compute_particle_force_element_adjacency(self):
        if self.model.soft_mesh_adjacency is None:
            raise ValueError("model.soft_mesh_adjacency is missing; finalize the model with ModelBuilder.")
        return self.model.soft_mesh_adjacency.init_vertex_adjacency(self.model.particle_count)

    def _compute_rigid_force_element_adjacency(self, model, joint_constraint_dim: np.ndarray):
        """Build body-to-constraint CSR adjacency in ascending joint order."""
        adjacency = RigidForceElementAdjacencyInfo()
        if self.joint_constraint_count == 0:
            adjacency.body_adj_joints = wp.empty(0, dtype=wp.int32, device=self.device)
            adjacency.body_adj_joints_offsets = wp.zeros(model.body_count + 1, dtype=wp.int32, device=self.device)
            return adjacency
        # FREE joints have no constraints; their applied forces are handled separately.
        # Keep disabled constraints here because joint_enabled can change between steps.
        constrained_joints = np.flatnonzero(joint_constraint_dim).astype(np.int32)
        body_ids = np.column_stack((model.joint_parent.numpy(), model.joint_child.numpy()))[constrained_joints].ravel()
        joint_ids = np.repeat(constrained_joints, 2)
        valid = body_ids >= 0  # Exclude world endpoints.
        body_ids, joint_ids = body_ids[valid], joint_ids[valid]
        # A stable sort preserves ascending joint order within each body.
        order = np.argsort(body_ids, kind="stable")
        offsets = np.zeros(model.body_count + 1, dtype=np.int32)
        offsets[1:] = np.cumsum(np.bincount(body_ids, minlength=model.body_count))
        adjacency.body_adj_joints = wp.array(joint_ids[order], dtype=wp.int32, device=self.device)
        adjacency.body_adj_joints_offsets = wp.array(offsets, dtype=wp.int32, device=self.device)
        return adjacency

    def _compute_tendon_force_element_adjacency(
        self, model: Model, body_colors: np.ndarray
    ) -> TendonForceElementAdjacencyInfo:
        """Build CSR adjacency for authored and possible dynamic bypass segments."""
        adjacency = TendonForceElementAdjacencyInfo()
        body_segments = [set() for _ in range(model.body_count)]

        if model.tendon_segment_count > 0:
            guide_bodies = model.tendon_guide_body.numpy()
            guide_flags = model.tendon_guide_flags.numpy()
            segment_left_guides = self.tendon_segment_guide_l.numpy()
            guide_left_segments = self.tendon_guide_seg_left.numpy()
            for segment, left_guide in enumerate(segment_left_guides):
                body_l = int(guide_bodies[left_guide])
                body_r = int(guide_bodies[left_guide + 1])
                if (
                    body_l >= 0
                    and body_r >= 0
                    and body_l != body_r
                    and len(model.body_color_groups) > 0
                    and body_colors[body_l] == body_colors[body_r]
                ):
                    raise ValueError(
                        "model.body_color_groups does not separate tendon segment endpoints; "
                        "call ModelBuilder.color() after adding tendons"
                    )
                if body_l >= 0:
                    body_segments[body_l].add(segment)
                if body_r >= 0:
                    body_segments[body_r].add(segment)

                right_guide = left_guide + 1
                # Deactivation reuses the left authored segment for the bypass to the following guide.
                if (guide_flags[right_guide] & int(TendonGuideFlags.DYNAMIC)) != 0 and guide_left_segments[
                    right_guide
                ] == segment:
                    bypass_body = int(guide_bodies[right_guide + 1])
                    if (
                        bypass_body >= 0
                        and body_l >= 0
                        and bypass_body != body_l
                        and len(model.body_color_groups) > 0
                        and body_colors[bypass_body] == body_colors[body_l]
                    ):
                        raise ValueError(
                            "model.body_color_groups does not separate dynamic tendon bypass endpoints; "
                            "call ModelBuilder.color() after adding tendons"
                        )
                    if bypass_body >= 0:
                        body_segments[bypass_body].add(segment)

        offsets = np.zeros(model.body_count + 1, dtype=np.int32)
        for body, segments in enumerate(body_segments):
            offsets[body + 1] = offsets[body] + len(segments)

        flat_segments = np.asarray(
            [segment for segments in body_segments for segment in sorted(segments)], dtype=np.int32
        )
        with wp.ScopedDevice("cpu"):
            adjacency.body_adj_segments = wp.array(flat_segments, dtype=wp.int32)
            adjacency.body_adj_segments_offsets = wp.array(offsets, dtype=wp.int32)
        return adjacency

    def _compute_body_particle_attachment_adjacency(self, model: Model) -> tuple[wp.array, wp.array]:
        """Build CSR adjacency from rigid bodies to particle-body attachments."""
        if model.attachment_particle_body_count == 0:
            return (
                wp.zeros(model.body_count + 1, dtype=wp.int32, device=self.device),
                wp.empty(0, dtype=wp.int32, device=self.device),
            )

        indices, offsets = build_vertex_adjacency_with_warp(
            model.attachment_particle_body_body.to("cpu"),
            model.body_count,
            count_kernel=_count_body_particle_attachments_per_body,
            fill_kernel=_fill_body_particle_attachments_per_body,
            values_per_entry=1,
        )
        return (
            wp.array(offsets, dtype=wp.int32, device=self.device),
            wp.array(indices, dtype=wp.int32, device=self.device),
        )

    # =====================================================
    # Main Solver Methods
    # =====================================================

    def _initialize_particle_body_attachments(self, state: State, dt: float) -> None:
        """Refresh attachment ALM metrics and retain multipliers once per step."""
        model = self.model
        wp.launch(
            kernel=step_particle_body_attachment_lambda_rho,
            dim=model.attachment_particle_body_count,
            inputs=[
                dt,
                self.rigid_avbd_gamma,
                model.attachment_particle_body_body,
                model.attachment_particle_body_particle,
                model.attachment_particle_body_stiffness,
                model.attachment_particle_body_enabled,
                state.particle_q,
                self.particle_q_prev,
                model.particle_inv_mass,
                model.particle_flags,
                self.body_inv_mass_effective,
                self.particle_adjacency,
                model.tri_indices,
                self._particle_tri_poses,
                model.tri_areas,
                model.tri_materials,
                model.edge_indices,
                self._edge_rest_angles,
                self._bending_yield_angles,
                model.edge_rest_length,
                model.edge_bending_properties,
                model.tet_indices,
                model.tet_poses,
                model.tet_materials,
                model.spring_indices,
                model.spring_rest_length,
                model.spring_stiffness,
                model.spring_damping,
            ],
            outputs=[self._attachment_particle_body_rho, self._attachment_particle_body_lambda],
            device=self.device,
        )

    def set_rigid_history_update(self, update: bool):
        """Set whether the next step() should update rigid solver history.

        When True (default), the step refreshes rigid contact state from the
        provided ``Contacts`` buffer: rebuilds per-body contact lists, initializes
        material coefficients/lambda/C0, and restores warm-start state when contact history
        is enabled (from each contact's own state when ``Contacts`` was not
        collided since the previous step, otherwise through
        ``Contacts.rigid_contact_match_index``).
        When False, the step reuses the current rigid contact lists and records
        without reinitializing them. Pass the same contact result/buffers
        used by the previous refresh; do not run collision into the contacts
        buffer between refreshes. Passing newly collided contacts while update is
        disabled can mismatch stale per-body contact lists with current contact
        rows. For the same reason, do not change a body's solvability (mass or
        kinematic flag) while update is disabled: the per-body lists depend on
        effective inverse mass and are not rebuilt until the next refresh.
        The per-particle contact adjacency is frozen with the same contract: its
        node ids index the contact buffer of the previous refresh, so passing a
        re-collided or smaller-capacity buffer while update is disabled reads
        the wrong records (or out of bounds).

        Joint constraint maintenance (C0 snapshot, lambda retention/decay, and
        automatic rho refresh) runs every step regardless of this flag via
        step_joint_C0_lambda_rho().
        Rigid contact history snapshotting also runs every step when enabled.
        Per-step contact maintenance (C0, conditioning, and lambda
        retention) also runs on the reused contact records.

        This setting applies only to the next call to :meth:`step` and is then
        reset to True.  Useful for substepping where collision detection frequency
        differs from the simulation step frequency.

        Args:
            update: If True, update rigid solver state. If False, reuse previous.
        """
        self._update_rigid_history = update

    def _get_edge_plastic_angle(self, state: State) -> wp.array[float]:
        """Validate state-local bending history without device synchronization."""
        angles = getattr(getattr(state, "vbd", None), "edge_plastic_angle", None)
        if (
            angles is None
            or angles.shape != (self.model.edge_count,)
            or angles.dtype != wp.float32
            or angles.device != self.device
        ):
            raise ValueError("state.vbd.edge_plastic_angle must be a float32 edge array on the solver device")
        if angles.requires_grad or (state.particle_q is not None and state.particle_q.requires_grad):
            raise ValueError("VBD bending plasticity does not support automatic differentiation")
        return angles

    @override
    def _observable_shape(self, kind: str, rows: int) -> tuple[int, ...]:
        """Give the residual history one row per iteration."""
        if kind == self.ObservableKind.SOLVER_RESIDUAL_HISTORY:
            return (self.iterations, rows)
        return super()._observable_shape(kind, rows)

    def step(
        self,
        state_in: State,
        state_out: State,
        control: Control,
        contacts: Contacts | None,
        dt: float,
        *,
        observables: SolverBase.Observables | None = None,
    ) -> None:
        """Execute one simulation timestep using VBD with compliant ALM for rigid constraints.

        The solver follows a 3-phase structure:

        1. Initialize: Forward integrate particles and rigid bodies, detect collisions, initialize contact state
        2. Iterate: Interleave particle and rigid-body VBD iterations
        3. Finalize: Update velocities and persistent state (Dahl friction, rod relaxation,
           and enabled membrane and bending plastic history)

        Registered histories for disabled plasticity modes pass through unchanged
        and do not affect the elastic response.

        To control rigid body substepping behavior, call set_rigid_history_update().
        When True (default), the step rebuilds rigid contact lists, re-initializes
        rigid contact state (material coefficients, lambda, C0), and restores from history if enabled.
        When False, reuses previous rigid contact state. The flag is reset to True when consumed.

        Args:
            state_in: Input state.
            state_out: Output state.
            control: Control inputs.
            contacts: Contact data produced by :meth:`~newton.CollisionPipeline.collide` (rigid-rigid and
                rigid-particle contacts), allocated with :meth:`~newton.CollisionPipeline.contacts`.
                If None, rigid contact handling is skipped. Note that particle self-contact (if enabled) does not
                depend on this argument.
            dt: Time step size.
            observables: Optional solver observable arrays allocated by :meth:`observables`.
                When ``CONTACT_F`` is requested, evaluate one wrench per body-body and rigid-soft
                contact record at the final configuration. See :ref:`vbd_contact_forces`.
                When ``SOLVER_RESIDUAL`` is requested, record each world's stationarity residual from the
                last iteration; ``SOLVER_RESIDUAL_HISTORY`` records one row per iteration. See
                :ref:`solver_residual_observable` and :ref:`vbd_residual_history`.

        Raises:
            ValueError: If direct tendon material solving is enabled with fewer than one iteration or external
                rigid-body integration.
            RuntimeError: If required rigid contact-matching data is unavailable, or contact history
                or particle prediction buffers need to be allocated or grown during graph capture.
            ValueError: If required rod material history arrays are missing or incompatible, or
                ``solver_residual_history`` was allocated for a different ``iterations`` count.
        """
        # Validate both material states before initialization can overwrite the input pose.
        if self._has_rod_visco_history:
            self._validate_rod_relaxation_state(state_in)
            self._validate_rod_relaxation_state(state_out)

        if self.tendon_material_direct and (self.iterations < 1 or self.integrate_with_external_rigid_solver):
            raise ValueError("Direct tendon material solving requires iterations >= 1 and internal rigid integration")
        contacts = self._resolve_step_contacts(contacts)
        self.validate_observables(observables, contacts)
        if (
            observables is not None
            and not self._TENDON_OBSERVABLES.isdisjoint(observables.kinds)
            and not self._solves_tendon_material
        ):
            raise ValueError("Tendon observables require VBD to solve the rigid bodies with at least one iteration.")
        if observables is not None and observables.is_requested(self.ObservableKind.SOLVER_RESIDUAL_HISTORY):
            history_rows = observables.solver_residual_history.shape[0]
            if history_rows != self.iterations:
                raise ValueError(
                    f"solver_residual_history has {history_rows} rows but the solver runs {self.iterations} "
                    "iterations; allocate observables again after changing iterations."
                )
        self._require_unreduced_contacts(contacts)
        self._validate_tendon_material_states(state_in, state_out)
        # Check persistent storage before any captured work can resize contact
        # buffers. A graph allocation is unavailable to an eager step before replay.
        if self.particle_contact_initialization and self.iterations > 0 and self.model.particle_count:
            if self._contact_predictor is None:
                if self.device.is_capturing:
                    raise RuntimeError(
                        "Enable particle_contact_initialization in the SolverVBD constructor "
                        "or run one uncaptured step before graph capture."
                    )
                self._contact_predictor = contact_predictor.ContactPredictor(self)
            if contacts is not None:
                self._contact_predictor.ensure_capacity(self, contacts.soft_contact_max)
        self._apply_module_options()
        if self._membrane_plasticity_enabled:
            metric_in = self._membrane_metric(state_in)
            metric_out = self._membrane_metric(state_out)
            wp.launch(
                membrane_plasticity.prepare_reference,
                dim=self.model.tri_count,
                inputs=[self.model.tri_poses, self._membrane_thresholds, metric_in],
                outputs=[self._effective_tri_poses, self._membrane_plasticity_status],
                device=self.device,
            )
        if self._bending_plasticity_enabled:
            angle_in = self._get_edge_plastic_angle(state_in)
            angle_out = self._get_edge_plastic_angle(state_out)
            wp.launch(
                particle_vbd_kernels.prepare_bending_rest_angles,
                dim=self.model.edge_count,
                inputs=[self.model.edge_rest_angle, angle_in, self._bending_yield_angles],
                outputs=[self._edge_rest_angles],
                device=self.device,
            )
        update_rigid = self._update_rigid_history
        self._update_rigid_history = True

        _Frequency = SolverBase.CollisionFrequencyType
        self._self_contact_mode_this_step, self._self_contact_freq_this_step = self._resolve_self_contact_schedule()
        self._rigid_mode_this_step = _Frequency.NONE
        self._rigid_freq_this_step = 1
        if self.collision_pipeline is not None:
            rigid_slot = SolverBase.CollisionSlot.RIGID
            self._rigid_mode_this_step = self._resolved_collision_frequency_type(rigid_slot)
            self._rigid_freq_this_step = self._collision_frequency[rigid_slot]

        self._validate_dat_collision_schedules()

        if control is None:
            control = self.model.control(clone_variables=False)

        self._apply_particle_kinematic_prologue(state_in, control)

        if self._pre_initialization_detection(state_in, dt):
            update_rigid = True

        # Must run BEFORE _initialize_rigid_bodies: the dynamic routing activation
        # decision has to see the accepted pose, but the inertial predictor inside
        # _initialize_rigid_bodies overwrites state_in.body_q in place.
        if self.tendon_segment_lambda is not None:
            self._load_tendon_history(state_in)
            self._snapshot_tendon_step_state()
            self._update_tendon_guide_active(self.model, state_in.body_q)
            self._prepare_tendon_route(self.model, 1.0e-8)
            self._rebaseline_tendon_geometry(state_in.body_q)
            self.tendon_segment_material_tension.zero_()
            if self.iterations == 0 or self.integrate_with_external_rigid_solver:
                self.tendon_segment_lambda.zero_()

        self._initialize_rigid_bodies(state_in, control, contacts, dt, update_rigid)
        if self.tendon_segment_lambda is not None and self.iterations and not self.integrate_with_external_rigid_solver:
            self._snapshot_tendon_extension(self.body_q_prev if self.model.body_count else state_in.body_q)
        self._initialize_particles(state_in, state_out, contacts, dt)
        if self.model.attachment_particle_body_count > 0:
            self._initialize_particle_body_attachments(state_in, dt)

        rigid_due, soft_due = self._collision_detection_due((_Frequency.PRE_POST_INIT,))
        # With contact history, the post-initialization pass carries the state just
        # restored, like the in-iteration passes; its match indices refer to the
        # pre-initialization pass, not to the previous step's snapshot.
        self._mid_step_detection(
            state_in,
            state_out,
            contacts,
            dt,
            rigid_due=rigid_due,
            soft_due=soft_due,
            preserve_history=self.rigid_contact_history,
        )

        world_residual = None
        if observables is not None and observables.is_requested(SolverBase.ObservableKind.SOLVER_RESIDUAL):
            world_residual = observables.solver_residual
            world_residual.zero_()
        residual_history = None
        if observables is not None and observables.is_requested(self.ObservableKind.SOLVER_RESIDUAL_HISTORY):
            residual_history = observables.solver_residual_history
            residual_history.zero_()

        for iter_num in range(self.iterations):
            rigid_due = self.collision_pipeline is not None and self._rigid_collision_is_due(iter_num)
            soft_due = self.particle_enable_self_contact and self._self_contact_is_due(iter_num)
            self._mid_step_detection(
                state_in, state_out, contacts, dt, rigid_due=rigid_due, soft_due=soft_due, preserve_history=True
            )
            # A refreshed angular rho is for later sweeps; the last sweep's dual update keeps the rho it solved with.
            if iter_num == self.iterations - 1:
                self._refresh_contact_angular_conditioning = False
            # Material can redistribute between fixed guides even without any rigid bodies.
            if self.tendon_segment_lambda is not None and not self.integrate_with_external_rigid_solver:
                self._update_tendon_routing(state_in, dt, False)
            # With a history, every sweep records its own row. Otherwise only the last sweep
            # records the residual, and the others pass None and skip it.
            if residual_history is not None:
                residual_out = residual_history[iter_num]
            else:
                residual_out = world_residual if iter_num == self.iterations - 1 else None
            self._solve_rigid_body_iteration(state_in, control, contacts, dt, residual_out)
            self._solve_particle_iteration(state_in, state_out, contacts, dt, residual_out)
            if self.model.attachment_particle_body_count > 0:
                wp.launch(
                    kernel=update_duals_particle_body_attachments,
                    dim=self.model.attachment_particle_body_count,
                    inputs=[
                        self.model.attachment_particle_body_body,
                        self.model.attachment_particle_body_particle,
                        self.model.attachment_particle_body_body_point,
                        self.model.attachment_particle_body_stiffness,
                        self.model.attachment_particle_body_enabled,
                        state_in.particle_q,
                        state_in.body_q,
                        self._attachment_particle_body_rho,
                    ],
                    outputs=[self._attachment_particle_body_lambda],
                    device=self.device,
                )

        if residual_history is not None and world_residual is not None and self.iterations > 0:
            wp.copy(world_residual, residual_history[self.iterations - 1])

        update_tendon_diagnostics = self.tendon_segment_lambda is not None and self._solves_tendon_material
        if update_tendon_diagnostics:
            # The final body update changes tendon geometry after the last
            # in-iteration material solve. Accept its route state before
            # reporting tension or carrying rest lengths into the next step.
            # Report wrap and material-budget errors at the accepted pose;
            # mid-iteration predictor overshoot can still recover.
            self._update_tendon_routing(state_in, dt, True)
            self._snapshot_tendon_segment_length_reference(state_in.body_q, dt)

        # Opt-in contact force export: evaluate at the final iterate while the pose history the
        # iterations used is still intact (finalization advances it below).
        if observables is not None and observables.is_requested(SolverBase.ObservableKind.CONTACT_F):
            self._export_contact_forces(state_in, state_out, contacts, dt, observables.contact_f)

        # Snapshot solved rigid contact state for next-frame warm-start.
        self._snapshot_rigid_contact_history(contacts)
        self._finalize_rigid_bodies(state_in, state_out, dt)
        if update_tendon_diagnostics:
            self._update_tendon_segment_diagnostics(state_out, dt)
            self._export_tendon_observables(observables)
        if self.iterations == 0 and self.model.particle_count > 0:
            wp.copy(state_out.particle_q, state_in.particle_q)
        self._finalize_particles(state_out, dt)
        if self._membrane_plasticity_enabled:
            if self.iterations == 0:
                if metric_in.ptr != metric_out.ptr:
                    wp.copy(metric_out, metric_in)
            else:
                wp.launch(
                    membrane_plasticity.update_metric,
                    dim=self.model.tri_count,
                    inputs=[
                        state_out.particle_q,
                        self.model.tri_indices,
                        self.model.tri_materials,
                        self.model.tri_poses,
                        self._effective_tri_poses,
                        self._membrane_thresholds,
                        self._membrane_bounds,
                        self._membrane_owned,
                        metric_in,
                    ],
                    outputs=[metric_out, self._membrane_plasticity_status],
                    device=self.device,
                )
        if self._bending_plasticity_enabled:
            if self.iterations == 0:
                if angle_in.ptr != angle_out.ptr:
                    wp.copy(angle_out, angle_in)
            else:
                wp.launch(
                    particle_vbd_kernels.update_bending_plasticity,
                    dim=self.model.edge_count,
                    inputs=[
                        state_out.particle_q,
                        self.model.edge_indices,
                        self.model.edge_bending_properties,
                        self._bending_yield_angles,
                        self._edge_rest_angles,
                        self._bending_owned,
                        angle_in,
                    ],
                    outputs=[angle_out],
                    device=self.device,
                )
        if self._inactive_plastic_histories and state_in is not state_out:
            for name in self._inactive_plastic_histories:
                src = getattr(getattr(state_in, "vbd", None), name, None)
                dst = getattr(getattr(state_out, "vbd", None), name, None)
                if src is not None and dst is not None and src.ptr != dst.ptr:
                    wp.copy(dst, src)
        self._save_tendon_history(state_out)

    @override
    def reset(
        self,
        state: State,
        world_mask: wp.array[wp.bool] | None = None,
        flags: StateFlags | int | None = None,
    ) -> None:
        """Reset rigid solver history and optional body and particle state for selected worlds.

        Body fields selected by *flags* are copied from the model defaults.
        Joint C0 and ALM dual history are zeroed immediately.
        Pose and enabled-rod friction history (curvature,
        stress, and increment) are rebaselined together from the next :meth:`step`
        input pose, after any intervening state edits or forward kinematics.
        Mutable tendon material and routing state is restored to its initialized
        values regardless of *flags*, as is the rod relaxation history (``state.vbd.relaxation_history``
        and ``state.vbd.relaxation_twist_reference``).
        REVOLUTE and one-axis-D6 winding re-anchors to the pose-equivalent angle
        nearest the authored rest coordinate or, when positive-stiffness limits
        span less than a full turn (beyond float32 rounding), to the one with the least limit violation
        (counting up to 0.1 rad past a bound as resting on it, then nearest
        rest); a pose alone cannot restore an independently intended multi-turn
        coordinate.
        Selected-world contact warm-start is cold-started when fresh rigid contacts
        are next processed. Internal rigid history is reset regardless of *flags*.
        When an external solver integrates the bodies, reset performs no rigid
        mutation; ``state`` and ``world_mask`` validation and particle reset still
        apply, but body State arrays are not accessed or validated.

        ``BODY_Q`` / ``BODY_QD`` copy ``model.body_q`` / ``model.body_qd`` into
        *state*; they do not restore a previously supplied state. A requested field
        is skipped if its *state* array is ``None``. If your initial pose differs
        from the model defaults, pass ``flags=0`` and author the pose any time
        before the next step; reset then preserves it and only clears VBD history.
        ``JOINT_Q`` / ``JOINT_QD`` are ignored (VBD uses maximal ``body_q`` /
        ``body_qd``); to reset from joint coordinates, run :func:`~newton.eval_fk`
        after reset so the resulting ``body_q`` supersedes reset's model copy.

        ``PARTICLE_Q`` / ``PARTICLE_QD`` likewise copy ``model.particle_q`` /
        ``model.particle_qd`` into *state* for particles in the selected worlds,
        using the same masking as the body fields (``world_mask=None`` also
        restores global ``world == -1`` particles; an explicit mask restores
        globals only through its final entry). One path covers both cloth and
        volumetric (tet) soft bodies, and it runs even when an external solver
        integrates the bodies or the model has none. A requested particle field is
        skipped if its *state* array is ``None``. Particle and body-particle solver
        contact history is rebuilt per step. Attachment multipliers are cleared
        in selected worlds and particle history is rebaselined at the next step.
        A ``PARTICLE_Q`` reset also restores the membrane metric to identity and
        zeros plastic angles on finite-yield hinges in the selected worlds.
        Velocity-only resets and ``flags=0`` preserve both plastic histories. Reset does not
        refresh the particle self-contact BVH; the next :meth:`step` refits it from
        the incoming positions. After a large reset displacement, call
        :meth:`rebuild_bvh` to restore acceleration-structure quality. Both reset
        and :meth:`rebuild_bvh` are graph-capturable, so either may run inside a
        captured episode-reset graph.

        Reset does not run collision detection, and :meth:`step` consumes the
        supplied contacts rather than rerunning
        :meth:`~newton.CollisionPipeline.collide`. After moving bodies or
        particles, regenerate contacts so stale soft contacts are not reused, and
        let the next :meth:`step` refresh rigid contact state. The next
        rigid :meth:`step` consumes the pose and rod rebaseline even when
        ``contacts=None``, so author the final pose (or run :func:`~newton.eval_fk`)
        before stepping; contact invalidation instead waits for a fresh refresh.
        VBD cold-starts its numeric contact state for reset-selected worlds.
        Frame-to-frame correspondence and sticky contact geometry remain owned by
        :class:`~newton.CollisionPipeline`; after a discontinuous episode reset,
        call :meth:`~newton.CollisionPipeline.reset_contact_matching` with the
        same world mask to discard that history. Reset does not change
        ``set_rigid_history_update()``; leave rigid history refresh enabled for the
        next contact-bearing step. Reusing contacts
        (``set_rigid_history_update(False)``) is unsupported only while contact
        invalidation is still pending.

        Args:
            state: The simulation state to reset (modified in place).
            world_mask: One-dimensional Warp boolean mask on the solver device.
                Shape ``(world_count + 1,)``, with the final entry selecting
                entities in global world ``-1``. ``None`` selects all local and
                global entities.
            flags: :class:`~newton.StateFlags` (or ``int``) selecting which body
                and particle fields to copy from the model defaults. VBD honors
                :attr:`~newton.StateFlags.BODY_Q`,
                :attr:`~newton.StateFlags.BODY_QD`,
                :attr:`~newton.StateFlags.PARTICLE_Q`, and
                :attr:`~newton.StateFlags.PARTICLE_QD`; ``None`` requests all flags.
        """
        if state is None:
            raise ValueError("'state' argument is required.")
        model = self.model
        world_mask = self._normalize_reset_world_mask(world_mask)

        flags_value = int(StateFlags.ALL if flags is None else flags)
        # Validate both histories before resetting any particle fields.
        membrane_reset = None
        bending_reset = None
        if flags_value & int(StateFlags.PARTICLE_Q):
            if self._membrane_plasticity_enabled:
                membrane_reset = self._membrane_metric(state)
            if self._bending_plasticity_enabled:
                bending_reset = self._get_edge_plastic_angle(state)

        # Only requested BODY flags reach the launch as actionable arrays; everything
        # else stays None so an unrequested (possibly wrong-device) State array never
        # binds, and a supplied array is itself the kernel's reset signal.
        body_q = None
        body_qd = None
        if self._integrates_rigid_bodies:
            if flags_value & int(StateFlags.BODY_Q) and state.body_q is not None:
                if state.body_q.device != self.device:
                    raise ValueError(
                        f"state.body_q is on device {state.body_q.device}, expected solver device {self.device}."
                    )
                body_q = state.body_q
            if flags_value & int(StateFlags.BODY_QD) and state.body_qd is not None:
                if state.body_qd.device != self.device:
                    raise ValueError(
                        f"state.body_qd is on device {state.body_qd.device}, expected solver device {self.device}."
                    )
                body_qd = state.body_qd
            if self._has_rod_visco_history:
                self._validate_rod_relaxation_state(state)

        # Particle state reset mirrors the rigid path: only a requested, on-device
        # State array binds, and a bound array is itself the kernel's per-field
        # reset signal. This runs before the rigid early-return so particle-only
        # models and external-rigid coupling still restore deformables.
        if model.particle_count > 0:
            particle_q = None
            particle_qd = None
            if flags_value & int(StateFlags.PARTICLE_Q) and state.particle_q is not None:
                if state.particle_q.device != self.device:
                    raise ValueError(
                        f"state.particle_q is on device {state.particle_q.device}, "
                        f"expected solver device {self.device}."
                    )
                particle_q = state.particle_q
            if flags_value & int(StateFlags.PARTICLE_QD) and state.particle_qd is not None:
                if state.particle_qd.device != self.device:
                    raise ValueError(
                        f"state.particle_qd is on device {state.particle_qd.device}, "
                        f"expected solver device {self.device}."
                    )
                particle_qd = state.particle_qd
            if particle_q is not None or particle_qd is not None:
                wp.launch(
                    kernel=reset_particle_state,
                    dim=model.particle_count,
                    inputs=[
                        world_mask,
                        world_mask is None,
                        model.world_count,
                        model.particle_world,
                        model.particle_q,
                        model.particle_qd,
                    ],
                    outputs=[particle_q, particle_qd],
                    device=self.device,
                )

        if membrane_reset is not None:
            wp.launch(
                membrane_plasticity.reset_metric,
                dim=model.tri_count,
                inputs=[self._membrane_world, world_mask, model.world_count],
                outputs=[membrane_reset],
                device=self.device,
            )

        if bending_reset is not None:
            wp.launch(
                particle_vbd_kernels.reset_bending_plasticity,
                dim=model.edge_count,
                inputs=[
                    world_mask,
                    world_mask is None,
                    model.world_count,
                    self._bending_world,
                    self._bending_yield_angles,
                    self._bending_owned,
                ],
                outputs=[bending_reset],
                device=self.device,
            )

        self._reset_tendon_state(state, world_mask)

        if model.attachment_particle_body_count > 0:
            wp.launch(
                kernel=reset_particle_body_attachment_state,
                dim=model.attachment_particle_body_count,
                inputs=[world_mask, world_mask is None, model.world_count, model.attachment_particle_body_world],
                outputs=[self._attachment_particle_body_lambda],
                device=self.device,
            )

        if not self._integrates_rigid_bodies:
            return

        # Rod relaxation history restarts from the model default (zero: relaxed at rest).
        if self._has_rod_visco_history:
            wp.launch(
                kernel=reset_rod_visco_history,
                dim=model.joint_count,
                inputs=[
                    world_mask,
                    world_mask is None,
                    model.world_count,
                    model.joint_world,
                    model.vbd.relaxation_history,
                    model.vbd.relaxation_twist_reference,
                ],
                outputs=[state.vbd.relaxation_history, state.vbd.relaxation_twist_reference],
                device=self.device,
            )

        # Entity-parallel launch over the widest lane: world slots (+1 global),
        # joints, and bodies (bodies only when copying model-default body state).
        reset_dim = max(
            model.world_count + 1,
            model.joint_count,
            model.body_count if (body_q is not None or body_qd is not None) else 0,
        )
        wp.launch(
            kernel=reset_rigid_state,
            dim=reset_dim,
            inputs=[
                world_mask,
                world_mask is None,
                model.world_count,
                model.body_world,
                model.joint_world,
                model.joint_qd_start,
                model.joint_dof_dim,
                model.body_q,
                model.body_qd,
            ],
            outputs=[
                body_q,
                body_qd,
                self.joint_C0_lin,
                self.joint_C0_ang,
                self.joint_lambda_lin,
                self.joint_lambda_ang,
                self.joint_drive_lambda,
                self.joint_limit_lambda,
                self._joint_mimics.lambda_ if self._has_joint_mimics else None,
                self._rigid_pose_rebaseline_mask,
                self._contact_history_reset_mask,
                self._contact_history_reset_pending,
            ],
            device=self.device,
        )

    def reset_relaxation_history(self, state: State, *, world_mask: wp.array[wp.bool] | None = None) -> None:
        """Set the rod relaxation history of selected worlds to the deformation of ``state.body_q``.

        The rods then start as a material fully relaxed in their current pose, for example a cable
        held in a measured shape long enough for its transient branches to decay. A new
        :class:`~newton.State` starts with the model's initial history. Its default is zero
        (relaxed in the rest configuration), so a deformed pose initially loads the branches
        at their instantaneous stiffness. Call this
        after authoring the pose (or :func:`~newton.eval_fk`) and before the next :meth:`step`;
        :meth:`reset` restores the model default. When VBD integrates the rod bodies, this also
        initializes reserved history while all branches are inactive. It is graph-capturable.
        Only the transient branches are relaxed: the equilibrium spring, rest shape, velocities,
        and Dahl history are unchanged.

        .. experimental::

           This method and the ``vbd:relaxation_*`` attributes may change without prior notice.

        Args:
            state: State whose pose defines the relaxed configuration; its
                ``vbd.relaxation_history`` and ``vbd.relaxation_twist_reference`` are modified in place.
            world_mask: One-dimensional Warp boolean mask on the solver device, with shape
                ``(world_count + 1,)``. The final entry selects global world ``-1``;
                ``None`` selects all local and global worlds, as in :meth:`reset`.

        Raises:
            ValueError: If the state, required arrays, or world mask are invalid.
        """
        if state is None:
            raise ValueError("'state' argument is required.")
        world_mask = self._normalize_reset_world_mask(world_mask)
        if not self._has_rod_visco_history:
            return
        self._validate_rod_relaxation_state(state)
        model = self.model
        if (
            state.body_q is None
            or state.body_q.dtype != wp.transform
            or state.body_q.shape != (model.body_count,)
            or state.body_q.device != self.device
        ):
            raise ValueError("state.body_q must match this model's shape, dtype, and device; use model.state().")
        wp.launch(
            kernel=relax_rod_visco_history,
            dim=model.joint_count,
            inputs=[
                world_mask,
                world_mask is None,
                model.world_count,
                model.joint_world,
                model.joint_type,
                model.joint_parent,
                model.joint_child,
                model.joint_X_p,
                model.joint_X_c,
                self.joint_rod_rest_kb_local,
                self.joint_rod_rest_twist,
                state.body_q,
            ],
            outputs=[state.vbd.relaxation_history, state.vbd.relaxation_twist_reference],
            block_dim=self._rigid_joint_block_dim,
            device=self.device,
        )

    def _snapshot_rigid_contact_history(self, contacts: Contacts | None, *, force: bool = False):
        """Snapshot solved contact state for persistent or in-step matched restoration."""
        if (not self.rigid_contact_history and not force) or contacts is None:
            return

        if not self._integrates_rigid_bodies:
            return

        contact_launch_dim = contacts.rigid_contact_max
        if contact_launch_dim == 0:
            return

        if self._prev_contact_lambda is None or self._prev_contact_lambda.shape[0] < contact_launch_dim:
            history_cap = 0 if self._prev_contact_lambda is None else self._prev_contact_lambda.shape[0]
            self._raise_if_capturing_resize("rigid contact history", history_cap, contact_launch_dim)
            self._init_rigid_contact_warmstart(contact_launch_dim)

        # Snapshot solved contact rows for the next step's warm-start.
        wp.launch(
            kernel=snapshot_body_body_contact_history,
            dim=contact_launch_dim,
            inputs=[
                contacts.rigid_contact_count,
                contacts.rigid_contact_normal,
                self.body_body_contact_lambda,
                self.body_body_contact_lambda_angular,
                contacts.contact_generation,
                self._contact_history_buffer_id(contacts),
            ],
            outputs=[
                self._prev_contact_lambda,
                self._prev_contact_lambda_angular,
                self._prev_contact_normal,
                self._prev_contact_frame,
            ],
            device=self.device,
        )

    def _init_rigid_penetration_free(self, model: Model, rigid_soft_dat_use_interval_arithmetic: bool):
        """Initialize rigid-soft DAT state and motion budgets.

        A particle-only model can still collide with static rigid shapes, so the
        zero-body case retains the particle-side DAT state with empty body arrays.
        """
        self.rigid_soft_dat_use_interval_arithmetic = rigid_soft_dat_use_interval_arithmetic

        if not self.rigid_soft_enable_dat:
            return

        if self.collision_pipeline is None:
            raise ValueError(
                "rigid_soft_enable_dat requires a solver-owned collision pipeline "
                "(pass collision_pipeline=CollisionPipeline(...) to SolverVBD): the DAT reference poses "
                "must be snapshotted at the exact detection instants the solver drives."
            )
        has_rigid_soft_queries = self.collision_pipeline._has_rigid_soft_queries
        if self.integrate_with_external_rigid_solver:
            raise ValueError("rigid_soft_enable_dat is not supported with an external rigid solver.")

        self.body_truncation_ts = wp.zeros(model.body_count, dtype=float, device=self.device)
        # Reference poses at the last rigid collision detection (mirror of
        # pos_prev_collision_detection): rigid pose updates accumulate from here and the
        # per-body motion budget below is measured from here.
        self.body_q_prev_collision_detection = wp.clone(model.body_q, device=self.device)

        self._init_rigid_dat_body_bounding_radius(model)

        # Every SDF pass prunes at soft_contact_gap + shape_margin + feature radius, and every
        # feature radius is at least the model's minimum particle radius, so the minimum particle
        # radius plus the minimum shape margin is a lower bound on every rigid-soft query radius.
        # Do not filter mutable ACTIVE/COLLIDE_PARTICLES flags: the pipeline's candidate tables
        # deliberately remain valid when those flags are enabled after construction.
        rigid_soft_query_radius_min = np.inf
        if has_rigid_soft_queries and model.particle_count > 0 and model.shape_count > 0:
            particle_radius_min = float(np.min(model.particle_radius.numpy()))
            shape_margin_min = float(np.min(model.shape_margin.numpy()))
            # A variant row can take a variant shape with a smaller margin after construction.
            variant_margin = model._variant_shape_geometry.get("shape_margin")
            if variant_margin is not None and variant_margin.shape[0] > 0:
                shape_margin_min = min(shape_margin_min, float(np.min(variant_margin.numpy())))
            rigid_soft_query_radius_min = (
                float(self.collision_pipeline.soft_contact_gap) + particle_radius_min + shape_margin_min
            )
            if not np.isfinite(rigid_soft_query_radius_min) or rigid_soft_query_radius_min <= 0.0:
                raise ValueError(
                    "rigid_soft_enable_dat requires a positive minimum rigid-soft query "
                    "radius (soft_contact_gap + minimum particle radius + minimum shape margin)"
                )

        self._rigid_soft_query_radius_min = rigid_soft_query_radius_min
        if np.isfinite(rigid_soft_query_radius_min):
            rigid_soft_max_displacement = 0.5 * self.dat_conservative_bound_relaxation * rigid_soft_query_radius_min
        else:
            rigid_soft_max_displacement = wp.inf
        self._rigid_dat_particle_max_displacement = rigid_soft_max_displacement
        self._rigid_dat_body_max_displacement = wp.full(
            model.body_count, rigid_soft_max_displacement, dtype=float, device=self.device
        )

    def _init_rigid_dat_body_bounding_radius(self, model: Model):
        """Compute a conservative surface radius about each rigid body's COM.

        The radius makes ``|translation| + |rotation angle| * radius`` bound the
        displacement of every represented surface point between collision detections.
        A body with variants gets a radius per variant, about that variant's COM;
        :meth:`notify_model_changed` selects it on the device.
        """
        from ...geometry import GeoType  # noqa: PLC0415

        def shape_local_reach(
            geo: int, scale: wp.vec3, source: Any, collision_radius: float, com_shape: wp.vec3
        ) -> float:
            """Return a conservative upper bound on the shape's distance about the body COM."""
            if geo == GeoType.SPHERE:
                return wp.length(com_shape) + wp.abs(scale[0])
            if geo == GeoType.CAPSULE:
                h = scale[1]
                p0 = wp.vec3(0.0, 0.0, -h)
                p1 = wp.vec3(0.0, 0.0, h)
                return wp.max(wp.length(p0 - com_shape), wp.length(p1 - com_shape)) + wp.abs(scale[0])
            if geo == GeoType.BOX:
                reach = 0.0
                for sx in (-1.0, 1.0):
                    for sy in (-1.0, 1.0):
                        for sz in (-1.0, 1.0):
                            corner = wp.vec3(sx * scale[0], sy * scale[1], sz * scale[2])
                            reach = wp.max(reach, wp.length(corner - com_shape))
                return reach
            if geo == GeoType.ELLIPSOID:
                # Conservative bounding sphere (over-approximates; only tightens truncation).
                radius = wp.max(wp.abs(scale[0]), wp.max(wp.abs(scale[1]), wp.abs(scale[2])))
                return wp.length(com_shape) + radius
            if geo in (GeoType.CYLINDER, GeoType.CONE):
                radius, h = scale[0], scale[1]
                # A sphere about the shape origin avoids underestimating the continuous rim.
                return wp.length(com_shape) + wp.length(wp.vec2(radius, h))
            if geo in (GeoType.MESH, GeoType.CONVEX_MESH):
                verts = getattr(source, "vertices", None)
                if verts is not None and len(verts) > 0:
                    points_shape = np.asarray(verts, dtype=np.float64) * np.asarray(scale, dtype=np.float64)
                    return float(
                        np.max(np.linalg.norm(points_shape - np.asarray(com_shape, dtype=np.float64)[None, :], axis=1))
                    )
            # Preserve a conservative fallback for geometry without explicit support points.
            return wp.length(com_shape) + collision_radius

        def max_reach(shapes: list[tuple], com: np.ndarray) -> float:
            """Largest reach about ``com`` of ``(type, scale, transform, source, collision radius)`` shapes."""
            result = 0.0
            for geo, scale, transform, source, collision_radius in shapes:
                X_bs = wp.transform(*transform)
                # com_shape is the body's Center of Mass in shape frame
                com_shape = wp.transform_point(wp.transform_inverse(X_bs), wp.vec3(*com))
                result = max(result, shape_local_reach(geo, wp.vec3(*scale), source, collision_radius, com_shape))
            return result

        # Collision flags are mutable, so cache every attached shape that could later be
        # enabled for rigid-soft queries. Variant rows are covered per variant below.
        shape_body = model.shape_body.numpy()
        variant_row = (
            model._shape_variant_row.numpy() if model._has_variant_rows else np.zeros(model.shape_count, dtype=bool)
        )
        body_shapes: list[list[tuple]] = [[] for _ in range(model.body_count)]
        shapes = list(
            zip(
                model.shape_type.numpy(),
                model.shape_scale.numpy(),
                model.shape_transform.numpy(),
                model.shape_source,
                model.shape_collision_radius.numpy(),
                strict=True,
            )
        )
        for shape_index, body_index in enumerate(shape_body.tolist()):
            if body_index >= 0 and not variant_row[shape_index]:
                body_shapes[body_index].append(shapes[shape_index])
        body_com = model.body_com.numpy()
        bounding_radius = np.array(
            [max_reach(body_shapes[body], body_com[body]) for body in range(model.body_count)], dtype=np.float32
        )
        self._rigid_dat_body_bounding_radius = wp.array(bounding_radius, dtype=float, device=self.device)

        # Per body with variants, the radius of each variant about that variant's COM. Bodies
        # replicated from one declaration share the variant shapes' part.
        self._rigid_dat_variant_radius_start = None
        self._rigid_dat_variant_radius = None
        if not model._has_body_variants:
            return
        geometry = model._variant_shape_geometry
        variant_shapes = list(
            zip(
                geometry["shape_type"].numpy(),
                geometry["shape_scale"].numpy(),
                geometry["shape_transform"].numpy(),
                model._variant_shape_source,
                geometry["shape_collision_radius"].numpy(),
                strict=True,
            )
        )
        row_shape = model._variant_row_shape.numpy()
        row_shape_start = model._variant_row_shape_start.numpy()
        variant_first = model._body_variant_first.numpy()
        variant_count = model._body_variant_count.numpy()
        inertia_start = model._body_variant_inertia_start.numpy()
        variant_com = model._variant_com.numpy()
        radius_start = np.full(model.body_count, -1, dtype=np.int32)
        radii: list[float] = []
        variant_reach: dict[tuple[int, int], float] = {}
        for body in np.flatnonzero(model._body_variant_set >= 0).tolist():
            radius_start[body] = len(radii)
            for variant in range(variant_count[body]):
                global_variant = variant_first[body] + variant
                k = inertia_start[body] + variant
                if (global_variant, k) not in variant_reach:
                    held = row_shape[row_shape_start[global_variant] : row_shape_start[global_variant + 1]]
                    variant_reach[global_variant, k] = max_reach(
                        [variant_shapes[q] for q in held.tolist() if q >= 0], variant_com[k]
                    )
                radii.append(max(variant_reach[global_variant, k], max_reach(body_shapes[body], variant_com[k])))
        self._rigid_dat_variant_radius_start = wp.array(radius_start, dtype=wp.int32, device=self.device)
        self._rigid_dat_variant_radius = wp.array(radii, dtype=float, device=self.device)
        self._select_rigid_dat_variant_radius()

    def _select_rigid_dat_variant_radius(self) -> None:
        """Set the DAT bounding radius of bodies with variants to that of their selected variant."""
        if getattr(self, "_rigid_dat_variant_radius", None) is None:
            return
        wp.launch(
            select_variant_bounding_radius,
            dim=self.model.body_count,
            inputs=[self.model.body_variant, self._rigid_dat_variant_radius_start, self._rigid_dat_variant_radius],
            outputs=[self._rigid_dat_body_bounding_radius],
            device=self.device,
        )

    def _reset_dat_references(self, state: State, *, reset_rigid_soft: bool, reset_particles: bool):
        """Reset selected DAT trajectory references at a collision checkpoint."""
        if reset_rigid_soft and self.model.body_count > 0:
            self.body_q_prev_collision_detection.assign(state.body_q)
        if reset_particles and self.model.particle_count > 0:
            self.pos_prev_collision_detection.assign(state.particle_q)
            self.particle_displacements.zero_()

    def _refresh_collision_sets(
        self,
        state: State,
        dt: float,
        *,
        run_rigid_collision: bool,
        run_soft_self_collision: bool,
    ):
        """Run selected collision detectors, then reset their DAT references."""
        if run_rigid_collision:
            self._run_rigid_collision(state, dt)
        if run_soft_self_collision:
            self._collision_detection_penetration_free(state, reset_reference=False)

        reset_rigid_soft = run_rigid_collision and self.rigid_soft_enable_dat
        reset_particles = reset_rigid_soft or (run_soft_self_collision and self.particle_enable_self_contact)
        if reset_rigid_soft or reset_particles:
            self._reset_dat_references(
                state,
                reset_rigid_soft=reset_rigid_soft,
                reset_particles=reset_particles,
            )

    def _rigid_penetration_free_truncation(self, state: State, contacts: Contacts | None):
        """Truncate accumulated rigid and particle updates against rigid-soft planes.

        Applied after the rigid bodies move (forward step and each body color of every
        VBD iteration, so no color accumulates forces against a pose past its plane).
        The adaptive plane depends on both sides' accumulated motion, so both resulting
        truncation factors are applied immediately. The particle-phase joint pass
        (:meth:`_penetration_free_truncation`) re-enforces the planes after particles move.
        """
        if not self.rigid_soft_enable_dat or contacts is None or state.body_q is None:
            return

        if self.model.particle_count > 0:
            self.truncation_ts.fill_(1.0)
        self.body_truncation_ts.fill_(1.0)

        if self.model.particle_count > 0 and contacts.soft_contact_max > 0:
            wp.launch(
                kernel=apply_rigid_soft_truncation,
                dim=contacts.soft_contact_max,
                inputs=[
                    contacts.soft_contact_count,
                    contacts.soft_contact_indices,
                    contacts.soft_contact_shape,
                    contacts.soft_contact_body_pos,
                    contacts.soft_contact_normal,
                    contacts.soft_contact_barycentric,
                    contacts.soft_contact_rigid_indices,
                    self.model.shape_body,
                    self.model.shape_transform,
                    self.model.shape_scale,
                    self.model.shape_source_ptr,
                    self.pos_prev_collision_detection,
                    self.particle_displacements,
                    self.body_q_prev_collision_detection,
                    state.body_q,
                    self.model.body_com,
                    self.dat_conservative_bound_relaxation,
                    self.rigid_soft_dat_use_interval_arithmetic,
                ],
                outputs=[
                    self.truncation_ts,
                    self.body_truncation_ts,
                ],
                device=self.device,
            )

        if self.model.particle_count > 0:
            max_displacement = self._rigid_dat_particle_max_displacement
            if self.particle_enable_self_contact:
                max_displacement = min(
                    max_displacement,
                    self._self_contact_query_radius * self.dat_conservative_bound_relaxation * 0.5,
                )
            wp.launch(
                kernel=apply_truncation_ts,
                dim=self.model.particle_count,
                inputs=[
                    self.pos_prev_collision_detection,
                    self.particle_displacements,
                    self.truncation_ts,
                    max_displacement,
                ],
                outputs=[
                    self.particle_displacements,
                    state.particle_q,
                ],
                device=self.device,
            )

        wp.launch(
            kernel=apply_body_truncation_ts,
            dim=self.model.body_count,
            inputs=[
                self.body_q_prev_collision_detection,
                self.model.body_com,
                self.body_truncation_ts,
                self._rigid_dat_body_bounding_radius,
                self._rigid_dat_body_max_displacement,
            ],
            outputs=[
                state.body_q,
            ],
            device=self.device,
        )

    def _penetration_free_truncation(self, state: State, contacts: Contacts | None):
        """
        Truncate the accumulated particle and rigid updates in ``state`` in place.

        When rigid DAT is enabled and ``contacts`` are provided, additionally
        truncates the accumulated rigid pose updates (``state.body_q`` relative to
        ``self.body_q_prev_collision_detection``) against the rigid-soft division planes,
        in the same pass that truncates the soft side.
        """
        # Rigid-soft DAT also applies to world-attached shapes, whose state has no
        # body_q. Warp accepts that null array because static rows never index it;
        # a model with actual bodies, however, must provide their current poses.
        rigid_dat_active = self.rigid_soft_enable_dat and contacts is not None
        if rigid_dat_active and self.model.body_count > 0 and state.body_q is None:
            raise ValueError("Rigid-soft DAT requires body_q for a model with rigid bodies")

        # Max displacement between collision detections (0.5 * gamma * detection slack
        # per side); displacements beyond it degenerate to isotropic truncation.
        max_displacement = wp.inf
        if self.particle_enable_self_contact:
            max_displacement = self._self_contact_query_radius * self.dat_conservative_bound_relaxation * 0.5
        if rigid_dat_active:
            max_displacement = min(max_displacement, self._rigid_dat_particle_max_displacement)

        self.truncation_ts.fill_(1.0)

        if self.particle_enable_self_contact:
            ##  parallel by collision and atomic operation
            wp.launch(
                kernel=apply_planar_truncation_parallel_by_collision,
                inputs=[
                    self.pos_prev_collision_detection,  # pos_prev_collision_detection: wp.array[wp.vec3],
                    self.particle_displacements,  # particle_displacements: wp.array[wp.vec3],
                    self.model.tri_indices,
                    self.model.edge_indices,
                    self.trimesh_collision_info,
                    self.dat_conservative_bound_relaxation,
                ],
                outputs=[
                    self.truncation_ts,
                ],
                dim=self.particle_self_contact_evaluation_kernel_launch_size,
                device=self.device,
            )

        if rigid_dat_active:
            # Joint rigid-soft pass: both sides of every contact are constrained against
            # the same division plane within this launch.
            self.body_truncation_ts.fill_(1.0)
            wp.launch(
                kernel=apply_rigid_soft_truncation,
                dim=contacts.soft_contact_max,
                inputs=[
                    contacts.soft_contact_count,
                    contacts.soft_contact_indices,
                    contacts.soft_contact_shape,
                    contacts.soft_contact_body_pos,
                    contacts.soft_contact_normal,
                    contacts.soft_contact_barycentric,
                    contacts.soft_contact_rigid_indices,
                    self.model.shape_body,
                    self.model.shape_transform,
                    self.model.shape_scale,
                    self.model.shape_source_ptr,
                    self.pos_prev_collision_detection,
                    self.particle_displacements,
                    self.body_q_prev_collision_detection,
                    state.body_q,
                    self.model.body_com,
                    self.dat_conservative_bound_relaxation,
                    self.rigid_soft_dat_use_interval_arithmetic,
                ],
                outputs=[
                    self.truncation_ts,
                    self.body_truncation_ts,
                ],
                device=self.device,
            )

        wp.launch(
            kernel=apply_truncation_ts,
            dim=self.model.particle_count,
            inputs=[
                self.pos_prev_collision_detection,
                self.particle_displacements,
                self.truncation_ts,
                max_displacement,
            ],
            outputs=[
                self.particle_displacements,
                state.particle_q,
            ],
            device=self.device,
        )

        if rigid_dat_active and self.model.body_count > 0:
            wp.launch(
                kernel=apply_body_truncation_ts,
                dim=self.model.body_count,
                inputs=[
                    self.body_q_prev_collision_detection,
                    self.model.body_com,
                    self.body_truncation_ts,
                    self._rigid_dat_body_bounding_radius,
                    self._rigid_dat_body_max_displacement,
                ],
                outputs=[
                    state.body_q,
                ],
                device=self.device,
            )

    def _apply_particle_kinematic_prologue(self, state_in: State, control: Control) -> None:
        """Record particle start positions and move kinematic particles to their targets before detection."""
        if self.model.particle_count == 0:
            return
        wp.launch(
            kernel=vbd_apply_particle_kinematic_targets,
            dim=self.model.particle_count,
            inputs=[self.model.particle_flags, control.particle_target_q],
            outputs=[state_in.particle_q, self.particle_q_prev],
            device=self.device,
        )

    def _initialize_particles(self, state_in: State, state_out: State, contacts: Contacts | None, dt: float):
        """Initialize particle positions for the VBD iteration."""
        model = self.model

        # Early exit if no particles
        if model.particle_count == 0:
            return

        # Without DAT, use the step-start particle positions as a fixed reference for
        # all VBD iterations. particle_displacements accumulates the inertial displacement
        # and VBD corrections, so the current iterate is reference + displacement.
        # Active DAT schedules establish this reference at collision-detection checkpoints.
        if not self.rigid_soft_enable_dat and not self.particle_enable_self_contact:
            self.pos_prev_collision_detection.assign(state_in.particle_q)
            self.particle_displacements.zero_()

        wp.launch(
            kernel=forward_step,
            inputs=[
                dt,
                model.gravity,
                model.particle_world,
                state_in.particle_q,
                state_in.particle_qd,
                self.model.particle_inv_mass,
                state_in.particle_f,
                self.model.particle_flags,
            ],
            outputs=[
                self.inertia,
                self.particle_displacements,
            ],
            dim=self.model.particle_count,
            device=self.device,
        )

        if (
            self.particle_contact_initialization
            and self.iterations > 0
            and (self.particle_enable_self_contact or (contacts is not None and contacts.soft_contact_max))
        ):
            self._contact_predictor.predict(self, state_in, state_out, contacts, dt)

        self._penetration_free_truncation(state_in, contacts)

    def _refresh_rigid_contact_state(
        self, contacts: Contacts | None, refresh: bool, *, restore_history: bool = False
    ) -> None:
        """Rebuild body-body contact lists and ALM contact state from ``contacts``.

        The once-per-step prologue calls this from :meth:`_initialize_rigid_bodies`
        (inside its ``self._integrates_rigid_bodies`` guard); rigid ``ITERATIONS``
        mode also calls it mid-solve after re-detection, where matched warm-start
        restores the in-flight contact state onto the refreshed contact set.
        No-op when this solver does not integrate rigid bodies. Undersizing is
        folded into ``refresh`` by the caller (``body_undersized``)."""
        if not self._integrates_rigid_bodies:
            return
        model = self.model
        # Contact C0 + history restore BEFORE integration: body_q is the collide frame
        # for all bodies (dynamic and kinematic) at this point.
        if refresh:
            if contacts is None:
                self.body_body_contact_counts.zero_()
            else:
                contact_launch_dim = contacts.rigid_contact_max

                if self.body_body_contact_normal_rho.shape[0] < contact_launch_dim:
                    self._raise_if_capturing_resize(
                        "body-body contact state",
                        self.body_body_contact_normal_rho.shape[0],
                        contact_launch_dim,
                    )
                    self._init_body_body_contact_state(contact_launch_dim)

                # Build body-body contact lists
                self.body_body_contact_counts.zero_()
                self.body_body_contact_overflow_max.zero_()
                wp.launch(
                    kernel=build_body_body_contact_lists,
                    dim=contact_launch_dim,
                    inputs=[
                        contacts.rigid_contact_count,
                        contacts.rigid_contact_shape0,
                        contacts.rigid_contact_shape1,
                        model.shape_body,
                        self.body_inv_mass_effective,
                        self._body_color,
                        self.body_body_contact_buffer_pre_alloc,
                    ],
                    outputs=[
                        self.body_body_contact_counts,
                        self.body_body_contact_indices,
                        self.body_body_contact_bodies,
                        self.body_body_contact_overflow_max,
                    ],
                    device=self.device,
                )
                wp.launch(
                    kernel=check_contact_overflow,
                    dim=1,
                    inputs=[self.body_body_contact_overflow_max, self.body_body_contact_buffer_pre_alloc, 0],
                    device=self.device,
                )

                # Restore body-body contact state from history and pre-compute material properties
                if (self.rigid_contact_history or restore_history) and contact_launch_dim > 0:
                    if contacts.rigid_contact_match_index is None or contacts.contact_matching_mode not in (
                        "latest",
                        "sticky",
                    ):
                        raise RuntimeError(
                            "Restoring rigid contact state requires Contacts with valid "
                            "contact-matching provenance. Use "
                            'CollisionPipeline(contact_matching="latest") or '
                            'CollisionPipeline(contact_matching="sticky"). '
                            f"Got contact_matching_mode={contacts.contact_matching_mode!r}."
                        )

                    history_required = contact_launch_dim
                    if self._prev_contact_lambda is None or self._prev_contact_lambda.shape[0] < history_required:
                        history_cap = 0 if self._prev_contact_lambda is None else self._prev_contact_lambda.shape[0]
                        self._raise_if_capturing_resize("rigid contact history", history_cap, history_required)
                        self._init_rigid_contact_warmstart(history_required)

                    history = RigidContactHistory()
                    history.lambda_ = self._prev_contact_lambda
                    history.lambda_angular = self._prev_contact_lambda_angular
                    history.normal = self._prev_contact_normal
                    restore_compliant_tangent_warmstart = int(contacts.contact_matching_mode == "latest")

                    wp.launch(
                        kernel=init_body_body_contacts_alm,
                        dim=contact_launch_dim,
                        inputs=[
                            contacts.rigid_contact_count,
                            contacts.rigid_contact_shape0,
                            contacts.rigid_contact_shape1,
                            contacts.rigid_contact_normal,
                            model.shape_material_ke,
                            model.shape_material_kd,
                            model.shape_material_mu,
                            model.shape_material_mu_torsional,
                            model.shape_material_mu_rolling,
                            model.shape_material_friction_mode,
                            restore_compliant_tangent_warmstart,
                            contacts.rigid_contact_match_index,
                            contacts.rigid_contact_match_generation,
                            contacts.contact_generation,
                            self._contact_history_buffer_id(contacts),
                            history,
                            self._prev_contact_frame,
                            self._contact_history_reset_pending,
                            self._contact_history_reset_mask,
                            model.shape_world,
                            model.shape_body,
                            model.body_world,
                        ],
                        outputs=[
                            self.body_body_contact_lambda,
                            self.body_body_contact_lambda_angular,
                            self.body_body_contact_material_kd,
                            self.body_body_contact_material_mu,
                            self.body_body_contact_material_ke,
                        ],
                        device=self.device,
                    )
                elif contact_launch_dim > 0:
                    wp.launch(
                        kernel=init_body_body_contact_materials,
                        inputs=[
                            contacts.rigid_contact_count,
                            contacts.rigid_contact_shape0,
                            contacts.rigid_contact_shape1,
                            model.shape_material_ke,
                            model.shape_material_kd,
                            model.shape_material_mu,
                            model.shape_material_mu_torsional,
                            model.shape_material_mu_rolling,
                            model.shape_material_friction_mode,
                        ],
                        outputs=[
                            self.body_body_contact_material_kd,
                            self.body_body_contact_material_mu,
                            self.body_body_contact_material_ke,
                        ],
                        dim=contact_launch_dim,
                        device=self.device,
                    )
                    # Contact-frame setup clears the angular multiplier of each row without a linear one.
                    self.body_body_contact_lambda.zero_()

                # A fresh refresh supersedes the prior contact rows, so consume the
                # pending reset (contact-reset state exists only with history on).
                if self.rigid_contact_history and contact_launch_dim > 0:
                    self._contact_history_reset_mask.zero_()
                    self._contact_history_reset_pending.zero_()

    def _refresh_body_particle_contact_state(self, contacts: Contacts | None, refresh: bool) -> None:
        """Rebuild body-particle contact lists and material state when needed."""
        model = self.model
        if (
            not refresh
            and model.particle_count > 0
            and contacts is not None
            and contacts.soft_contact_max > 0
            and (
                self.body_particle_contact_material_ke.shape[0] < contacts.soft_contact_max
                or not self._particle_contact_adjacency_initialized
            )
        ):
            refresh = True

        if model.particle_count == 0 or not refresh or contacts is None:
            return

        if self._integrates_rigid_bodies:
            self.body_particle_contact_counts.zero_()
            self.body_particle_contact_overflow_max.zero_()
            wp.launch(
                kernel=build_body_particle_contact_lists,
                dim=contacts.soft_contact_max,
                inputs=[
                    contacts.soft_contact_count,
                    contacts.soft_contact_shape,
                    model.shape_body,
                    self.body_inv_mass_effective,
                    self.body_particle_contact_buffer_pre_alloc,
                ],
                outputs=[
                    self.body_particle_contact_counts,
                    self.body_particle_contact_indices,
                    self.body_particle_contact_overflow_max,
                ],
                device=self.device,
            )
            wp.launch(
                kernel=check_contact_overflow,
                dim=1,
                inputs=[self.body_particle_contact_overflow_max, self.body_particle_contact_buffer_pre_alloc, 1],
                device=self.device,
            )

        soft_contact_launch_dim = contacts.soft_contact_max
        if self.body_particle_contact_material_ke.shape[0] < soft_contact_launch_dim:
            self._raise_if_capturing_resize(
                "body-particle contact state",
                self.body_particle_contact_material_ke.shape[0],
                soft_contact_launch_dim,
            )
            self._init_body_particle_contact_state(soft_contact_launch_dim)
        wp.launch(
            kernel=init_body_particle_contacts,
            inputs=[
                contacts.soft_contact_count,
                contacts.soft_contact_shape,
                model.soft_contact_ke,
                model.soft_contact_kd,
                model.soft_contact_mu,
                model.shape_material_ke,
                model.shape_material_kd,
                model.shape_material_mu,
                model.shape_material_friction_mode,
            ],
            outputs=[
                self.body_particle_contact_material_ke,
                self.body_particle_contact_material_kd,
                self.body_particle_contact_material_mu,
            ],
            dim=soft_contact_launch_dim,
            device=self.device,
        )

        if model.particle_count > 0:
            if self._particle_contact_use_gather:
                self._particle_contact_head.fill_(-1)
                if contacts.soft_contact_max > 0:
                    wp.launch(
                        kernel=build_particle_body_contact_adjacency_active,
                        dim=contacts.soft_contact_max,
                        inputs=[
                            contacts.soft_contact_indices,
                            contacts.soft_contact_count,
                            contacts.soft_contact_max,
                            self._particle_contact_head,
                            self._particle_contact_next,
                        ],
                        device=self.device,
                    )
            self._particle_contact_adjacency_initialized = True

    def _mesh_recovery_data(self, contacts: Contacts) -> MeshRecoveryData:
        recovery = contacts._mesh_recovery_contacts
        return recovery or self._empty_mesh_recovery

    def _step_body_body_contact_frame(
        self,
        contacts: Contacts,
        body_q: wp.array[wp.transform],
        dt: float,
        lambda_retention: float,
        *,
        mid_step: bool = False,
        recovery_body: wp.array | None = None,
    ) -> None:
        """Update rigid-contact C0, conditioning, and lambda state."""
        if not self._integrates_rigid_bodies or contacts.rigid_contact_max == 0:
            return
        model = self.model
        wp.launch(
            kernel=step_body_body_contact_C0_lambda,
            dim=contacts.rigid_contact_max,
            inputs=[
                contacts.rigid_contact_count,
                contacts.rigid_contact_shape0,
                contacts.rigid_contact_shape1,
                contacts.rigid_contact_point0,
                contacts.rigid_contact_point1,
                contacts.rigid_contact_offset0,
                contacts.rigid_contact_offset1,
                contacts.rigid_contact_normal,
                contacts.rigid_contact_margin0,
                contacts.rigid_contact_margin1,
                model.shape_body,
                model.body_flags,
                self.body_inv_mass_effective,
                self.body_inv_inertia_effective,
                model.body_com,
                self.body_structural_k,
                int(BodyFlags.PROXY),
                body_q,
                lambda_retention,
                1.0 / (dt * dt),
                self.body_body_contact_material_ke,
                self.rigid_contact_alpha,
                self._mesh_recovery_data(contacts),
                contacts.contact_generation,
                self._recovery_step_start_q if mid_step else body_q,
                recovery_body,
                self.body_body_contact_material_mu,
            ],
            outputs=[
                self.body_body_contact_normal_rho,
                self.body_body_contact_C0,
                self.body_body_contact_lambda,
                self.body_body_contact_tangent_rho,
                self.body_body_contact_torsional_rho,
                self.body_body_contact_rolling_rho,
                self.body_body_contact_lambda_angular,
            ],
            device=self.device,
        )
        # Frame setup reseeds rho; refresh joint-aware angular conditioning on the next sweep.
        self._refresh_contact_angular_conditioning = self.body_contact_free_angular_compliance.shape[0] > 0

    def _initialize_rigid_bodies(
        self,
        state_in: State,
        control: Control,
        contacts: Contacts | None,
        dt: float,
        refresh: bool,
    ) -> None:
        """Initialize rigid body states before the VBD iterations.

        Performs forward integration and initializes contact state when contacts are provided.

        If contacts is None, rigid contact-related work is skipped:
        no per-body contact lists are built, and no contact state is initialized or restored.

        If control provides joint_f, per-DOF joint forces are mapped to body spatial
        wrenches and included in the forward integration (shifting the inertial target).

        The ``refresh`` input controls whether rigid contact lists and contact
        state are rebuilt. It may be promoted locally when contact state needs
        first-time allocation or resizing.

        """
        model = self.model
        rigid_capacity = contacts.rigid_contact_max if contacts is not None else 0
        # Rigid undersizing is folded into ``refresh`` here (the rigid helper
        # relies on the caller for this); particle undersizing is handled inside
        # _refresh_body_particle_contact_state, so no soft capacity is needed here.
        body_undersized = self._integrates_rigid_bodies and self.body_body_contact_normal_rho.shape[0] < rigid_capacity

        # Rigid contact history is cross-replay-persistent state: allocating it
        # during capture records a `wp.zeros` fill into the graph, which then
        # re-zeros the warm-start buffers on every replay -- silently
        # equivalent to `rigid_contact_history=False`. So this guard fires
        # unconditionally when capturing, regardless of the device's
        # allocation-during-capture support.
        if self.device.is_capturing and self._integrates_rigid_bodies and self.rigid_contact_history:
            history_capacity = 0 if self._prev_contact_lambda is None else self._prev_contact_lambda.shape[0]
            if history_capacity < rigid_capacity:
                raise RuntimeError(
                    "SolverVBD contact history must be allocated before graph capture. "
                    "Construct CollisionPipeline before SolverVBD, or run one uncaptured solver step before capture."
                )

        refresh = refresh or body_undersized

        # ---------------------------
        # Rigid-only initialization
        # ---------------------------
        self._refresh_contact_angular_conditioning = False
        if self._integrates_rigid_bodies:
            self._refresh_rigid_contact_state(contacts, refresh)

            # Freeze material history in the input pose's twist chart before forward prediction.
            if self._enable_rod_visco:
                wp.launch(
                    kernel=prepare_rod_visco_step,
                    inputs=[
                        dt,
                        model.joint_type,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_X_p,
                        model.joint_X_c,
                        self.joint_rod_rest_kb_local,
                        self.joint_rod_rest_twist,
                        state_in.body_q,
                        self._joint_visco,
                        state_in.vbd.relaxation_history,
                        state_in.vbd.relaxation_twist_reference,
                    ],
                    outputs=[self._joint_visco_step, self._joint_visco_center, self._joint_visco_center_force],
                    dim=model.joint_count,
                    block_dim=self._rigid_joint_block_dim,
                    device=self.device,
                )

            # Per-step lambda retention, C0, and ALM auto-rho
            # (body_q is still collide frame here).
            recovery_body = None
            refresh_recovery = False
            if contacts is not None and contacts._mesh_recovery_contacts is not None:
                mode = self._rigid_mode_this_step
                frequency = self.CollisionFrequencyType
                refresh_recovery = mode in (frequency.PRE_POST_INIT, frequency.ITERATIONS)
                redetect_before_solve = mode == frequency.PRE_POST_INIT or (
                    mode == frequency.ITERATIONS and self._rigid_freq_this_step == 1
                )
                if self.iterations > 0 and not redetect_before_solve:
                    recovery_body = self._recovery_body
            if contacts is not None and contacts.rigid_contact_max > 0:
                self._step_body_body_contact_frame(
                    contacts,
                    state_in.body_q,
                    dt,
                    self.rigid_avbd_gamma,
                    recovery_body=recovery_body,
                )

            # Accumulate joint_f into body wrenches (scratch buffer avoids mutating user state).
            body_f_for_integration = state_in.body_f
            if model.joint_count > 0 and control is not None and control.joint_f is not None:
                wp.copy(self._body_f_for_integration, state_in.body_f)
                body_f_for_integration = self._body_f_for_integration
                wp.launch(
                    kernel=apply_joint_forces,
                    dim=model.joint_count,
                    inputs=[
                        state_in.body_q,
                        model.body_com,
                        model.joint_type,
                        model.joint_enabled,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_X_p,
                        model.joint_X_c,
                        model.joint_qd_start,
                        model.joint_dof_dim,
                        model.joint_axis,
                        control.joint_f,
                        dt,
                    ],
                    outputs=[
                        body_f_for_integration,
                        None,  # joint_impulse: VBD does not populate body_parent_f
                    ],
                    device=self.device,
                )

            # Forward integrate rigid bodies (body_q modified in-place for dynamic bodies only).
            wp.launch(
                kernel=forward_step_rigid_bodies,
                inputs=[
                    dt,
                    model.gravity,
                    model.body_world,
                    self._rigid_pose_rebaseline_mask,
                    body_f_for_integration,
                    model.body_com,
                    model.body_inertia,
                    self.body_inv_mass_effective,
                    self.body_inv_inertia_effective,
                    state_in.body_q,  # input/output
                    state_in.body_qd,  # input/output
                ],
                outputs=[
                    self.body_q_prev,  # rebaselined for flagged worlds (first step / reset)
                    self.body_inertia_q,
                    self._recovery_step_start_q if refresh_recovery else None,
                    recovery_body,
                ],
                dim=model.body_count,
                block_dim=self._rigid_body_block_dim,
                device=self.device,
            )

            # Truncate the forward step against the division planes before any
            # solve iterations run on the predicted poses.
            self._rigid_penetration_free_truncation(state_in, contacts)

            if self.joint_constraint_count > 0:
                # Per-step joint setup: C0 snapshot, lambda retention,
                # and automatic per-row rho refresh.
                wp.launch(
                    kernel=step_joint_C0_lambda_rho,
                    dim=model.joint_count,
                    inputs=[
                        model.joint_type,
                        model.joint_world,
                        model.joint_enabled,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_X_p,
                        model.joint_X_c,
                        model.joint_axis,
                        model.joint_qd_start,
                        model.joint_dof_dim,
                        self.joint_rod_rest_kb_local,
                        self.joint_rod_rest_twist,
                        state_in.body_q,
                        self.body_q_prev,
                        model.body_q,
                        self.joint_rest_angle,
                        self._rigid_pose_rebaseline_mask,
                        self.joint_constraint_start,
                        self.joint_constraint_dim,
                        self.rigid_avbd_gamma,
                        self.joint_material_k,
                        model.joint_target_ke,
                        model.joint_target_kd,
                        model.joint_limit_lower,
                        model.joint_limit_upper,
                        model.joint_limit_ke,
                        1.0 / (dt * dt),
                        model.body_com,
                        self.body_inv_mass_effective,
                        self.body_inv_inertia_effective,
                    ],
                    outputs=[
                        self.joint_C0_lin,
                        self.joint_C0_ang,
                        self.joint_lambda_lin,
                        self.joint_lambda_ang,
                        self.joint_rho,
                        self.joint_drive_limit_support,
                        self.joint_drive_lambda,
                        self.joint_limit_lambda,
                        self.joint_angle_prev,
                    ],
                    block_dim=self._rigid_joint_block_dim,
                    device=self.device,
                )

            if self._has_joint_mimics:
                wp.launch(
                    seed_joint_mimic_rho,
                    dim=model.joint_count,
                    inputs=[
                        self._joint_mimics,
                        state_in.body_q,
                        self.body_inv_mass_effective,
                        self.body_inv_inertia_effective,
                        1.0 / (dt * dt),
                        self.rigid_avbd_gamma,
                    ],
                    device=self.device,
                )

            # Compute rod bend/twist Dahl hysteresis parameters once per timestep.
            if self.enable_dahl_friction and model.joint_count > 0:
                wp.launch(
                    kernel=compute_rod_dahl_parameters,
                    inputs=[
                        model.joint_type,
                        model.joint_enabled,
                        model.joint_world,
                        self._rigid_pose_rebaseline_mask,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_X_p,
                        model.joint_X_c,
                        self.joint_constraint_start,
                        self.joint_material_k,
                        self.joint_rod_rest_kb_local,
                        self.joint_rod_rest_twist,
                        self.body_q_prev,
                        self.joint_sigma_prev,
                        self.joint_kappa_prev,
                        self.joint_dkappa_prev,
                        self.joint_dahl_eps_max,
                        self.joint_dahl_tau,
                    ],
                    outputs=[
                        self.joint_sigma_start,
                        self.joint_C_fric,
                    ],
                    dim=model.joint_count,
                    block_dim=self._rigid_joint_block_dim,
                    device=self.device,
                )

            # The forward step and any enabled rod update have consumed the mask.
            self._rigid_pose_rebaseline_mask.zero_()

        self._refresh_body_particle_contact_state(contacts, refresh)

    def _solve_particle_iteration(
        self,
        state_in: State,
        state_out: State,
        contacts: Contacts | None,
        dt: float,
        world_residual: wp.array[float] | None = None,
    ):
        """Solve one VBD iteration for particles."""
        model = self.model

        # Select rigid-body poses for particle-rigid contact evaluation
        if self.integrate_with_external_rigid_solver:
            body_q_for_particles = state_out.body_q
            body_q_prev_for_particles = state_in.body_q
            body_qd_for_particles = state_out.body_qd
        else:
            body_q_for_particles = state_in.body_q
            if model.body_count > 0:
                body_q_prev_for_particles = self.body_q_prev
            else:
                body_q_prev_for_particles = None
            body_qd_for_particles = state_in.body_qd

        # Early exit if no particles
        if model.particle_count == 0:
            return

        contact_filter = (
            _make_soft_contact_filter_data(model, contacts, state_in.particle_q, body_q_for_particles)
            if contacts is not None
            else None
        )

        # Zero out forces and hessians
        self.particle_forces.zero_()
        self.particle_hessians.zero_()

        # Iterate over color groups
        for color in range(len(self.model.particle_color_groups)):
            if model.attachment_particle_body_count > 0:
                wp.launch(
                    kernel=accumulate_body_particle_attachment_force_and_hessian,
                    dim=model.attachment_particle_body_count,
                    inputs=[
                        dt,
                        color,
                        self.particle_q_prev,
                        state_in.particle_q,
                        model.particle_colors,
                        body_q_for_particles,
                        body_q_prev_for_particles,
                        model.attachment_particle_body_body,
                        model.attachment_particle_body_particle,
                        model.attachment_particle_body_body_point,
                        model.attachment_particle_body_stiffness,
                        model.attachment_particle_body_damping,
                        model.attachment_particle_body_enabled,
                        self._attachment_particle_body_rho,
                        self._attachment_particle_body_lambda,
                    ],
                    outputs=[self.particle_forces, self.particle_hessians],
                    device=self.device,
                )

            if contacts is not None and contacts.soft_contact_max > 0:
                contact_material_and_body_inputs = [
                    self.body_particle_contact_material_ke,
                    self.body_particle_contact_material_kd,
                    self.body_particle_contact_material_mu,
                    model.shape_body,
                    body_q_for_particles,
                    body_q_prev_for_particles,
                    body_qd_for_particles,
                    model.body_com,
                    contacts.soft_contact_shape,
                    contacts.soft_contact_body_pos,
                    contacts.soft_contact_body_vel,
                    contacts.soft_contact_normal,
                    model.shape_margin,
                    contacts.soft_contact_barycentric,
                ]
                if self._particle_contact_use_gather:
                    # Deterministic modes: one thread per colored particle, no output atomics.
                    wp.launch(
                        kernel=gather_particle_body_contact_force_and_hessian,
                        dim=self.model.particle_color_groups[color].size,
                        block_dim=_PARTICLE_CONTACT_GATHER_BLOCK_DIM,
                        inputs=[
                            dt,
                            self.model.particle_color_groups[color],
                            self.particle_q_prev,
                            state_in.particle_q,
                            self.friction_epsilon,
                            self.rigid_soft_contact_use_log_barrier,
                            model.particle_radius,
                            contacts.soft_contact_indices,
                            self._particle_contact_head,
                            self._particle_contact_next,
                            *contact_material_and_body_inputs,
                            contact_filter,
                        ],
                        outputs=[
                            self.particle_forces,
                            self.particle_hessians,
                        ],
                        device=self.device,
                    )
                else:
                    # Default: one record per thread over the active prefix, atomics into the
                    # active color's corners. The worker grid is host-static (graph-safe).
                    wp.launch(
                        kernel=scatter_particle_body_contact_force_and_hessian,
                        dim=self._particle_contact_worker_count,
                        inputs=[
                            dt,
                            color,
                            self.particle_q_prev,
                            state_in.particle_q,
                            self.model.particle_colors,
                            self.friction_epsilon,
                            self.rigid_soft_contact_use_log_barrier,
                            model.particle_radius,
                            contacts.soft_contact_indices,
                            contacts.soft_contact_count,
                            contact_filter,
                            contacts.soft_contact_max,
                            self._particle_contact_worker_count,
                            *contact_material_and_body_inputs,
                        ],
                        outputs=[
                            self.particle_forces,
                            self.particle_hessians,
                        ],
                        device=self.device,
                    )

            if model.spring_count:
                wp.launch(
                    kernel=accumulate_spring_force_and_hessian,
                    inputs=[
                        dt,
                        color,
                        self.particle_q_prev,
                        state_in.particle_q,
                        self.model.particle_colors,
                        model.spring_count,
                        self.model.spring_indices,
                        self.model.spring_rest_length,
                        self.model.spring_stiffness,
                        self.model.spring_damping,
                    ],
                    outputs=[self.particle_forces, self.particle_hessians],
                    dim=model.spring_count,
                    device=self.device,
                )

            if self.particle_enable_self_contact:
                contact_inputs = [
                    model.tri_indices,
                    model.edge_indices,
                    self.trimesh_collision_info,
                    self.particle_self_contact_margin,
                    model.soft_contact_ke,
                    model.soft_contact_kd,
                    model.soft_contact_mu,
                    self.friction_epsilon,
                    self._self_contact_edge_edge_parallel_epsilon,
                ]
                outputs = [self.particle_forces, self.particle_hessians]
                if self._self_contact_gather is not None:
                    self._self_contact_gather.accumulate(
                        model.particle_color_groups[color],
                        dt,
                        self.particle_q_prev,
                        state_in.particle_q,
                        self.particle_adjacency,
                        contact_inputs,
                        outputs,
                    )
                else:
                    wp.launch(
                        kernel=accumulate_self_contact_force_and_hessian,
                        dim=self.particle_self_contact_evaluation_kernel_launch_size,
                        inputs=[
                            dt,
                            color,
                            self.particle_q_prev,
                            state_in.particle_q,
                            model.particle_colors,
                            *contact_inputs,
                        ],
                        outputs=outputs,
                        device=self.device,
                        max_blocks=model.device.sm_count,
                    )
            if self.use_particle_tile_solve:
                particle_count_in_color = self.model.particle_color_groups[color].size
                per_block = self._tiled_elasticity_particles_per_block
                blocks = (particle_count_in_color + per_block - 1) // per_block
                wp.launch(
                    kernel=self._tiled_elasticity_kernel,
                    dim=blocks * per_block * TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE,
                    block_dim=per_block * TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE,
                    inputs=[
                        dt,
                        self.model.particle_color_groups[color],
                        self.particle_q_prev,
                        state_in.particle_q,
                        self.model.particle_mass,
                        self.inertia,
                        self.model.particle_flags,
                        self.model.tri_indices,
                        self._particle_tri_poses,
                        self.model.tri_materials,
                        self.model.tri_areas,
                        self.model.edge_indices,
                        self._edge_rest_angles,
                        self._bending_yield_angles,
                        self.model.edge_rest_length,
                        self.model.edge_bending_properties,
                        self.model.tet_indices,
                        self.model.tet_poses,
                        self.model.tet_materials,
                        self.particle_adjacency,
                        self.particle_forces,
                        self.particle_hessians,
                        self.model.particle_world,
                    ],
                    outputs=[
                        self.particle_displacements,
                        world_residual,
                    ],
                    device=self.device,
                )
            else:
                wp.launch(
                    kernel=solve_elasticity,
                    dim=self.model.particle_color_groups[color].size,
                    inputs=[
                        dt,
                        self.model.particle_color_groups[color],
                        self.particle_q_prev,
                        state_in.particle_q,
                        self.model.particle_mass,
                        self.inertia,
                        self.model.particle_flags,
                        self.model.tri_indices,
                        self._particle_tri_poses,
                        self.model.tri_materials,
                        self.model.tri_areas,
                        self.model.edge_indices,
                        self._edge_rest_angles,
                        self._bending_yield_angles,
                        self.model.edge_rest_length,
                        self.model.edge_bending_properties,
                        self.model.tet_indices,
                        self.model.tet_poses,
                        self.model.tet_materials,
                        self.particle_adjacency,
                        self.particle_forces,
                        self.particle_hessians,
                        self.model.particle_world,
                    ],
                    outputs=[
                        self.particle_displacements,
                        world_residual,
                    ],
                    device=self.device,
                )
            self._penetration_free_truncation(state_in, contacts)

        wp.copy(state_out.particle_q, state_in.particle_q)

    def _update_tendon_routing(self, state_in: State, dt: float, report_diagnostics: bool) -> None:
        """Update VBD routed-tendon geometry and rolling rest transfer for this iteration."""
        model = self.model
        if model.tendon_segment_count == 0:
            return

        self._update_tendon_attachments(model, state_in.body_q, 1)

        self._update_tendon_cone_rows(model, state_in.body_q, report_diagnostics)

        self._solve_tendon_material(
            state_in.body_q,
            state_in.body_qd,
            self.body_q_prev if model.body_count else None,
            dt,
            damping_from_pose_delta=True,
            accepted_pose=report_diagnostics,
        )

    def _snapshot_tendon_segment_length_reference(self, body_q: wp.array[wp.transform], dt: float) -> None:
        """Preserve previous-pose segment lengths through rigid finalization."""
        model = self.model
        # Native VBD does not accumulate XPBD delta lambdas, so this existing
        # per-segment scratch can hold the damping reference until finalization.
        wp.launch(
            kernel=snapshot_tendon_segment_length_reference,
            dim=model.tendon_segment_count,
            inputs=[
                dt,
                body_q,
                self.body_q_prev if model.body_count else None,
                model.body_com,
                model.tendon_guide_body,
                model.tendon_guide_type,
                model.tendon_guide_offset,
                model.tendon_guide_axis,
                self.tendon_segment_attachment_l_local,
                self.tendon_segment_attachment_r_local,
                self.tendon_segment_active,
                self.tendon_segment_active_guide_l,
                self.tendon_segment_active_guide_r,
            ],
            outputs=[self.tendon_segment_delta_lambda],
            device=self.device,
        )

    def _update_tendon_segment_diagnostics(self, state_out: State, dt: float) -> None:
        """Update tendon geometry and damping from the accepted rigid pose."""
        model = self.model
        wp.launch(
            kernel=update_tendon_segment_diagnostics,
            dim=model.tendon_segment_count,
            inputs=[
                dt,
                state_out.body_q,
                model.tendon_guide_body,
                self.tendon_segment_attachment_l_local,
                self.tendon_segment_attachment_r_local,
                self.tendon_segment_material_length,
                self._tendon_elasticity,
                self.tendon_segment_active_damping,
                self._tendon_extension_start,
                self._tendon_other_rates,
                self.tendon_segment_active,
                self.tendon_segment_active_guide_l,
                self.tendon_segment_active_guide_r,
                self.tendon_segment_delta_lambda,
            ],
            outputs=[
                self.tendon_segment_attachment_l,
                self.tendon_segment_attachment_r,
                self.tendon_segment_material_tension,
                self.tendon_segment_damping_tension,
                self.tendon_segment_lambda,
            ],
            device=self.device,
        )

    def _solve_rigid_body_iteration(
        self,
        state_in: State,
        control: Control,
        contacts: Contacts | None,
        dt: float,
        world_residual: wp.array[float] | None = None,
    ):
        """Solve one rigid-body VBD iteration (per-iteration phase).

        Accumulates contact and joint forces/hessians, solves 6x6 rigid body systems per color,
        and updates ALM multipliers.
        """
        if not self._integrates_rigid_bodies:
            return
        model = self.model
        refresh_contact_angular_conditioning = int(
            self._refresh_contact_angular_conditioning and contacts is not None and contacts.rigid_contact_max > 0
        )
        self._refresh_contact_angular_conditioning = False
        contact_filter = (
            _make_soft_contact_filter_data(
                model,
                contacts,
                state_in.particle_q,
                state_in.body_q,
            )
            if contacts is not None
            else None
        )
        # Zero out forces and hessians
        self._body_contact_scratch.zero_()

        body_color_groups = model.body_color_groups

        # Gauss-Seidel-style per-color updates
        for color in range(len(body_color_groups)):
            color_group = body_color_groups[color]
            solve_block_dim, body_contact_block_dim, particle_contact_block_dim = self._rigid_color_block_dims[color]

            if model.attachment_particle_body_count > 0:
                wp.launch(
                    kernel=accumulate_body_particle_attachments_per_body,
                    dim=color_group.size,
                    inputs=[
                        dt,
                        color_group,
                        state_in.particle_q,
                        self.particle_q_prev,
                        state_in.body_q,
                        self.body_q_prev,
                        model.body_com,
                        self.body_inv_mass_effective,
                        model.attachment_particle_body_particle,
                        model.attachment_particle_body_body_point,
                        model.attachment_particle_body_stiffness,
                        model.attachment_particle_body_damping,
                        model.attachment_particle_body_enabled,
                        self._attachment_particle_body_rho,
                        self._attachment_particle_body_lambda,
                        self.body_particle_attachment_offsets,
                        self.body_particle_attachment_indices,
                    ],
                    outputs=[
                        self.body_forces,
                        self.body_torques,
                        self.body_hessian_ll,
                        self.body_hessian_al,
                        self.body_hessian_aa,
                    ],
                    device=self.device,
                )

            if self._has_joint_mimics:
                wp.launch(
                    accumulate_joint_mimics,
                    dim=model.joint_count,
                    inputs=[self._joint_mimics, state_in.body_q, self.body_inv_mass_effective, color],
                    outputs=[
                        self.body_forces,
                        self.body_torques,
                        self.body_hessian_ll,
                        self.body_hessian_al,
                        self.body_hessian_aa,
                    ],
                    device=self.device,
                )

            # Accumulate body-particle contact forces/hessians for bodies in this color
            if model.particle_count > 0 and contacts is not None:
                wp.launch(
                    kernel=accumulate_body_particle_contacts_per_body,
                    dim=color_group.size * self._body_particle_contact_threads,
                    inputs=[
                        dt,
                        color_group,
                        self._body_particle_contact_threads,
                        state_in.particle_q,
                        self.particle_q_prev,
                        model.particle_radius,
                        self.body_q_prev,
                        state_in.body_q,
                        state_in.body_qd,
                        model.body_com,
                        self.body_inv_mass_effective,
                        model.shape_body,
                        self.friction_epsilon,
                        self.rigid_soft_contact_use_log_barrier,
                        self.body_particle_contact_material_ke,
                        self.body_particle_contact_material_kd,
                        self.body_particle_contact_material_mu,
                        contacts.soft_contact_count,
                        contacts.soft_contact_indices,
                        contacts.soft_contact_shape,
                        contacts.soft_contact_body_pos,
                        contacts.soft_contact_body_vel,
                        contacts.soft_contact_normal,
                        contacts.soft_contact_barycentric,
                        model.shape_margin,
                        self.body_particle_contact_buffer_pre_alloc,
                        self.body_particle_contact_counts,
                        self.body_particle_contact_indices,
                        contact_filter,
                    ],
                    outputs=[
                        self.body_forces,
                        self.body_torques,
                        self.body_hessian_ll,
                        self.body_hessian_al,
                        self.body_hessian_aa,
                    ],
                    block_dim=particle_contact_block_dim,
                    device=self.device,
                )

            # Accumulate body-body (rigid-rigid) contact forces and Hessians on bodies (per-body, per-color)
            if contacts is not None and model.shape_count > 0:
                wp.launch(
                    kernel=accumulate_body_body_contacts_per_body,
                    dim=color_group.size * _NUM_CONTACT_THREADS_PER_BODY,
                    inputs=[
                        dt,
                        color_group,
                        self.body_q_prev,
                        state_in.body_q,
                        model.body_com,
                        self.body_body_contact_normal_rho,
                        self.body_body_contact_material_ke,
                        self.body_body_contact_material_kd,
                        self.body_body_contact_material_mu,
                        self.body_body_contact_tangent_rho,
                        self.body_body_contact_torsional_rho,
                        self.body_body_contact_rolling_rho,
                        self.body_body_contact_lambda,
                        self.body_body_contact_lambda_angular,
                        self.body_body_contact_C0,
                        self._mesh_recovery_data(contacts),
                        contacts.contact_generation,
                        self.rigid_contact_alpha,
                        contacts.rigid_contact_count,
                        contacts.rigid_contact_shape0,
                        contacts.rigid_contact_shape1,
                        contacts.rigid_contact_point0,
                        contacts.rigid_contact_point1,
                        contacts.rigid_contact_surface_velocity,
                        contacts.rigid_contact_offset0,
                        contacts.rigid_contact_offset1,
                        contacts.rigid_contact_normal,
                        contacts.rigid_contact_margin0,
                        contacts.rigid_contact_margin1,
                        self.body_body_contact_buffer_pre_alloc,
                        self.body_body_contact_counts,
                        self.body_body_contact_indices,
                        self.body_body_contact_bodies,
                    ],
                    outputs=[
                        self.body_forces,
                        self.body_torques,
                        self.body_hessian_ll,
                        self.body_hessian_al,
                        self.body_hessian_aa,
                    ],
                    block_dim=body_contact_block_dim,
                    device=self.device,
                )

            wp.launch(
                kernel=self._solve_rigid_body_kernel,
                inputs=[
                    dt,
                    refresh_contact_angular_conditioning,
                    color_group,
                    state_in.body_q,
                    self.body_q_prev,
                    model.body_q,
                    model.body_mass,
                    self.body_inv_mass_effective,
                    model.body_inertia,
                    self.body_inv_inertia_effective,
                    self.body_inertia_q,
                    model.body_com,
                    self.body_body_contact_counts,
                    self.rigid_adjacency,
                    model.joint_type,
                    model.joint_enabled,
                    model.joint_parent,
                    model.joint_child,
                    model.joint_X_p,
                    model.joint_X_c,
                    model.joint_axis,
                    self.joint_rod_rest_kb_local,
                    self.joint_rod_rest_twist,
                    model.joint_qd_start,
                    model.joint_target_q_start,
                    self.joint_constraint_start,
                    self.joint_rho,
                    self.joint_material_k,
                    self.rigid_joint_linear_ke,
                    self.rigid_joint_angular_ke,
                    self.joint_penalty_kd,
                    self.joint_sigma_start,
                    self.joint_C_fric,
                    self._joint_visco_step,
                    self._joint_visco_center,
                    self._joint_visco_center_force,
                    model.joint_target_ke,
                    model.joint_target_kd,
                    control.joint_target_q,
                    control.joint_target_qd,
                    model.joint_limit_lower,
                    model.joint_limit_upper,
                    model.joint_limit_ke,
                    model.joint_limit_kd,
                    self.joint_drive_limit_support,
                    self.joint_drive_lambda,
                    self.joint_limit_lambda,
                    self.joint_lambda_lin,
                    self.joint_lambda_ang,
                    self.joint_C0_lin,
                    self.joint_C0_ang,
                    self.rigid_joint_alpha,
                    model.joint_dof_dim,
                    self.joint_rest_angle,
                    self.joint_angle_prev,
                    self.body_forces,
                    self.body_torques,
                    self.body_hessian_ll,
                    self.body_hessian_al,
                    self.body_hessian_aa,
                    self.tendon_adjacency,
                    model.tendon_guide_body,
                    model.tendon_guide_type,
                    model.tendon_guide_offset,
                    model.tendon_guide_axis,
                    self.tendon_guide_cone_seg_l,
                    self.tendon_guide_cone_seg_r,
                    self.tendon_guide_cap_ratio,
                    self.tendon_segment_material_length,
                    self.tendon_segment_attachment_l_local,
                    self.tendon_segment_attachment_r_local,
                    self._tendon_elasticity,
                    self.tendon_segment_active_damping,
                    self._tendon_extension_start,
                    self._tendon_other_rates,
                    self.tendon_segment_active,
                    self.tendon_segment_active_guide_l,
                    self.tendon_segment_active_guide_r,
                    model.body_world,
                ],
                outputs=[
                    state_in.body_q,
                    self.body_contact_free_angular_compliance,
                    world_residual,
                ],
                dim=color_group.size,
                block_dim=solve_block_dim,
                device=self.device,
            )
            # Truncate this color's pose updates before the next color accumulates
            # forces against them; the last color also feeds the dual updates.
            self._rigid_penetration_free_truncation(state_in, contacts)

        if self._has_joint_mimics:
            wp.launch(
                update_joint_mimic_duals,
                dim=model.joint_count,
                inputs=[self._joint_mimics, state_in.body_q],
                device=self.device,
            )

        if contacts is not None and contacts.rigid_contact_max > 0 and model.shape_count > 0:
            wp.launch(
                kernel=create_update_duals_body_body_contacts(refresh_contact_angular_conditioning == 1),
                dim=contacts.rigid_contact_max,
                inputs=[
                    contacts.rigid_contact_count,
                    contacts.rigid_contact_shape0,
                    contacts.rigid_contact_shape1,
                    contacts.rigid_contact_point0,
                    contacts.rigid_contact_point1,
                    contacts.rigid_contact_surface_velocity,
                    contacts.rigid_contact_offset0,
                    contacts.rigid_contact_offset1,
                    contacts.rigid_contact_normal,
                    contacts.rigid_contact_margin0,
                    contacts.rigid_contact_margin1,
                    model.shape_body,
                    state_in.body_q,
                    self.body_q_prev,
                    self.body_contact_free_angular_compliance,
                    refresh_contact_angular_conditioning,
                    dt,
                    self.body_body_contact_material_mu,
                    self.body_body_contact_C0,
                    self._mesh_recovery_data(contacts),
                    contacts.contact_generation,
                    self.rigid_contact_alpha,
                    self.body_body_contact_material_ke,
                    self.body_body_contact_tangent_rho,
                    self.body_body_contact_normal_rho,
                    self.body_body_contact_torsional_rho,  # input/output
                    self.body_body_contact_rolling_rho,  # input/output
                    self.body_body_contact_lambda,  # input/output
                    self.body_body_contact_lambda_angular,  # input/output
                ],
                device=self.device,
            )

        if self.joint_constraint_count > 0:
            wp.launch(
                kernel=update_duals_joint,
                dim=model.joint_count,
                inputs=[
                    model.joint_type,
                    model.joint_enabled,
                    model.joint_parent,
                    model.joint_child,
                    model.joint_X_p,
                    model.joint_X_c,
                    model.joint_axis,
                    self.joint_rod_rest_kb_local,
                    self.joint_rod_rest_twist,
                    model.joint_qd_start,
                    model.joint_target_q_start,
                    self.joint_constraint_start,
                    state_in.body_q,
                    self.body_q_prev,
                    model.body_q,
                    model.joint_dof_dim,
                    self.joint_C0_lin,
                    self.joint_C0_ang,
                    self.rigid_joint_alpha,
                    self.joint_material_k,
                    self.joint_rho,
                    model.joint_target_ke,
                    model.joint_target_kd,
                    control.joint_target_q,
                    control.joint_target_qd,
                    model.joint_limit_lower,
                    model.joint_limit_upper,
                    model.joint_limit_ke,
                    model.joint_limit_kd,
                    self.joint_rest_angle,
                    self.joint_angle_prev,
                    self.joint_drive_limit_support,
                    dt,
                    self.joint_lambda_lin,  # input/output
                    self.joint_lambda_ang,  # input/output
                    self.joint_drive_lambda,  # input/output
                    self.joint_limit_lambda,  # input/output
                ],
                block_dim=self._rigid_joint_block_dim,
                device=self.device,
            )

    def _export_contact_forces(
        self, state_in: State, state_out: State, contacts: Contacts, dt: float, contact_f: wp.array[wp.spatial_vector]
    ) -> None:
        """Evaluate requested contact wrenches directly into the observable array.

        Both evaluations read the final iterate together with the pose history the last iteration
        used, so they never change the solve. Must run before rigid finalization advances ``body_q_prev``.
        """
        # Clear unowned rigid rows and soft rows when no particles are present as well as padding.
        contact_f.zero_()
        self._export_body_body_contact_forces(state_in, contacts, dt, contact_f)
        if contacts.soft_contact_max > 0 and self.model.particle_count > 0:
            # Slicing creates a view, not a device allocation, including during graph capture.
            self._export_body_particle_contact_forces(
                state_in, state_out, contacts, dt, contact_f[contacts.rigid_contact_max :]
            )

    def _export_body_body_contact_forces(
        self, state_in: State, contacts: Contacts, dt: float, contact_f: wp.array[wp.spatial_vector]
    ) -> None:
        """Evaluate one wrench per body-body contact record when this solver integrates the bodies."""
        if not self._integrates_rigid_bodies:
            return

        model = self.model
        rigid_contact_max = contacts.rigid_contact_max
        if rigid_contact_max == 0:
            return

        # The rigid prologue sized the per-contact state to this buffer; the iterate poses live in
        # state_in.body_q and body_q_prev still holds the step-start history the iterations used.
        wp.launch(
            kernel=compute_body_body_contact_forces,
            dim=rigid_contact_max,
            inputs=[
                float(dt),
                contacts.rigid_contact_count,
                contacts.rigid_contact_shape0,
                contacts.rigid_contact_shape1,
                contacts.rigid_contact_point0,
                contacts.rigid_contact_point1,
                contacts.rigid_contact_surface_velocity,
                contacts.rigid_contact_offset0,
                contacts.rigid_contact_offset1,
                contacts.rigid_contact_normal,
                contacts.rigid_contact_margin0,
                contacts.rigid_contact_margin1,
                model.shape_body,
                state_in.body_q,
                self.body_q_prev,
                model.body_com,
                self.body_body_contact_normal_rho,
                self.body_body_contact_material_ke,
                self.body_body_contact_material_kd,
                self.body_body_contact_material_mu,
                self.body_body_contact_tangent_rho,
                self.body_body_contact_lambda,
                self.body_body_contact_lambda_angular,
                self.body_body_contact_C0,
                self._mesh_recovery_data(contacts),
                contacts.contact_generation,
                self.rigid_contact_alpha,
            ],
            outputs=[contact_f],
            device=self.device,
        )

    def _export_body_particle_contact_forces(
        self, state_in: State, state_out: State, contacts: Contacts, dt: float, contact_f: wp.array[wp.spatial_vector]
    ) -> None:
        """Evaluate one wrench per body-particle contact record."""
        model = self.model
        soft_contact_max = contacts.soft_contact_max

        # Same body pose selection as _solve_particle_iteration: the particle side evaluated these
        # contacts against exactly these arrays in the last iteration.
        if self.integrate_with_external_rigid_solver:
            body_q = state_out.body_q
            body_q_prev = state_in.body_q
            body_qd = state_out.body_qd
        else:
            body_q = state_in.body_q
            body_q_prev = self.body_q_prev if model.body_count > 0 else None
            body_qd = state_in.body_qd

        wp.launch(
            kernel=compute_body_particle_contact_forces,
            dim=soft_contact_max,
            inputs=[
                dt,
                state_in.particle_q,
                self.particle_q_prev,
                model.particle_radius,
                model.shape_body,
                body_q,
                body_q_prev,
                body_qd,
                model.body_com,
                self.friction_epsilon,
                self.rigid_soft_contact_use_log_barrier,
                self.body_particle_contact_material_ke,
                self.body_particle_contact_material_kd,
                self.body_particle_contact_material_mu,
                contacts.soft_contact_count,
                _make_soft_contact_filter_data(model, contacts, state_in.particle_q, body_q),
                contacts.soft_contact_indices,
                contacts.soft_contact_shape,
                contacts.soft_contact_body_pos,
                contacts.soft_contact_body_vel,
                contacts.soft_contact_normal,
                contacts.soft_contact_barycentric,
                model.shape_margin,
            ],
            outputs=[contact_f],
            device=self.device,
        )

    def collect_rigid_contact_forces(
        self,
        body_q: wp.array[wp.transform],
        body_q_prev: wp.array[wp.transform],
        contacts: Contacts | None,
        dt: float,
    ) -> tuple[
        wp.array[wp.int32],
        wp.array[wp.int32],
        wp.array[wp.vec3],
        wp.array[wp.vec3],
        wp.array[wp.vec3],
        wp.array[wp.int32],
    ]:
        """Collect per-contact rigid contact forces and world-space application points.

        Args:
            body_q: Current body transforms (world frame),
                typically ``state_out.body_q`` after a ``step()`` call.
            body_q_prev: Effective previous-pose history used by the step (world frame).
                Snapshot ``solver.body_q_prev`` before :meth:`step` (it is advanced
                after the step). On a first or reset step, overwrite each rebaselined
                row with that step's input ``body_q`` so its reported force matches the
                solve. For externally integrated bodies, pass the external solver's
                previous transforms.
            contacts: Contact data buffers containing rigid
                contact geometry/material references. If None, the function
                returns default zero/sentinel outputs.
            dt: Time step size [s].

        Note:
            Call after collision generation and ``step()`` with the same
            ``Contacts`` buffer. If rigid contact state is absent or undersized,
            this returns sentinel/zero outputs without growing output buffers.
            Output buffers persist and grow on demand; they do not shrink, so
            iterate up to the returned ``rigid_contact_count`` rather than the
            array length.
            The outputs omit torsional and rolling friction couples, so they do not
            reconstruct the full contact wrench when angular friction is active.

        Returns:
            tuple[
                wp.array[wp.int32],
                wp.array[wp.int32],
                wp.array[wp.vec3],
                wp.array[wp.vec3],
                wp.array[wp.vec3],
                wp.array[wp.int32],
            ]: Tuple of per-contact outputs:
                - body0: Body index for shape0, int32.
                - body1: Body index for shape1, int32.
                - point0_world: World-space contact point on body0, wp.vec3 [m].
                - point1_world: World-space contact point on body1, wp.vec3 [m].
                - force_on_body1: Contact force applied to body1 in world frame, wp.vec3 [N].
                - rigid_contact_count: Length-1 active rigid-contact count, int32.
        """
        max_contacts = contacts.rigid_contact_max if contacts is not None else 0

        missing_rigid_state = any(
            arr is None or arr.shape[0] < max_contacts
            for arr in (
                getattr(self, "body_body_contact_normal_rho", None),
                getattr(self, "body_body_contact_material_ke", None),
                getattr(self, "body_body_contact_material_kd", None),
                getattr(self, "body_body_contact_material_mu", None),
                getattr(self, "body_body_contact_tangent_rho", None),
                getattr(self, "body_body_contact_lambda", None),
                getattr(self, "body_body_contact_lambda_angular", None),
                getattr(self, "body_body_contact_C0", None),
            )
        )
        no_contact_capacity = contacts is None or max_contacts == 0

        if no_contact_capacity or missing_rigid_state:
            if contacts is not None and contacts.rigid_contact_force is not None:
                contacts.rigid_contact_force.zero_()
            if self._rigid_contact_body0.shape[0] > 0:
                self._rigid_contact_body0.fill_(-1)
                self._rigid_contact_body1.fill_(-1)
                self._rigid_contact_point0_world.zero_()
                self._rigid_contact_point1_world.zero_()
            return (
                self._rigid_contact_body0,
                self._rigid_contact_body1,
                self._rigid_contact_point0_world,
                self._rigid_contact_point1_world,
                contacts.rigid_contact_force if contacts is not None else self._rigid_contact_zero_force,
                self._rigid_contact_zero_count,
            )

        # Type narrowing: remaining path requires a valid Contacts instance.
        assert contacts is not None

        output_capacity = self._rigid_contact_body0.shape[0]
        if output_capacity < max_contacts:
            self._raise_if_capturing_resize("rigid contact output", output_capacity, max_contacts)
            self._rigid_contact_body0 = wp.full(max_contacts, -1, dtype=wp.int32, device=self.device)
            self._rigid_contact_body1 = wp.full(max_contacts, -1, dtype=wp.int32, device=self.device)
            self._rigid_contact_point0_world = wp.zeros(max_contacts, dtype=wp.vec3, device=self.device)
            self._rigid_contact_point1_world = wp.zeros(max_contacts, dtype=wp.vec3, device=self.device)
            self._rigid_contact_pure_torque_on_body1 = wp.zeros(max_contacts, dtype=wp.vec3, device=self.device)

        wp.launch(
            kernel=compute_rigid_contact_forces,
            dim=max_contacts,
            inputs=[
                float(dt),
                contacts.rigid_contact_count,
                contacts.rigid_contact_shape0,
                contacts.rigid_contact_shape1,
                contacts.rigid_contact_point0,
                contacts.rigid_contact_point1,
                contacts.rigid_contact_surface_velocity,
                contacts.rigid_contact_offset0,
                contacts.rigid_contact_offset1,
                contacts.rigid_contact_normal,
                contacts.rigid_contact_margin0,
                contacts.rigid_contact_margin1,
                self.model.shape_body,
                body_q,
                body_q_prev,
                self.model.body_com,
                self.body_body_contact_normal_rho,
                self.body_body_contact_material_ke,
                self.body_body_contact_material_kd,
                self.body_body_contact_material_mu,
                self.body_body_contact_tangent_rho,
                self.body_body_contact_lambda,
                self.body_body_contact_lambda_angular,
                self.body_body_contact_C0,
                self._mesh_recovery_data(contacts),
                contacts.contact_generation,
                self.rigid_contact_alpha,
            ],
            outputs=[
                self._rigid_contact_body0,
                self._rigid_contact_body1,
                self._rigid_contact_point0_world,
                self._rigid_contact_point1_world,
                contacts.rigid_contact_force,
                self._rigid_contact_pure_torque_on_body1,
            ],
            device=self.device,
        )

        return (
            self._rigid_contact_body0,
            self._rigid_contact_body1,
            self._rigid_contact_point0_world,
            self._rigid_contact_point1_world,
            contacts.rigid_contact_force,
            contacts.rigid_contact_count,
        )

    def _finalize_particles(self, state_out: State, dt: float):
        """Finalize particle velocities after VBD iterations."""
        # Early exit if no particles
        if self.model.particle_count == 0:
            return

        wp.launch(
            kernel=update_velocity,
            inputs=[dt, self.particle_q_prev, state_out.particle_q, state_out.particle_qd],
            dim=self.model.particle_count,
            device=self.device,
        )

    def _finalize_rigid_bodies(self, state_in: State, state_out: State, dt: float):
        """Finalize rigid body velocities and rod material history after VBD iterations.

        Updates velocities using BDF1, Dahl hysteresis, and the output State's rod relaxation history.
        Also transfers the final body poses from state_in to state_out.
        """
        model = self.model

        # Early exit if no rigid bodies or rigid bodies are driven by an external solver
        if not self._integrates_rigid_bodies:
            return

        wp.launch(
            kernel=update_body_velocity,
            inputs=[
                dt,
                state_in.body_q,
                model.body_com,
            ],
            outputs=[self.body_q_prev, state_out.body_qd, state_in.body_qd, state_out.body_q],
            dim=model.body_count,
            block_dim=self._rigid_body_block_dim,
            device=self.device,
        )

        if self.enable_dahl_friction and model.joint_count > 0:
            wp.launch(
                kernel=update_rod_dahl_state,
                inputs=[
                    model.joint_type,
                    model.joint_enabled,
                    model.joint_parent,
                    model.joint_child,
                    model.joint_X_p,
                    model.joint_X_c,
                    self.joint_constraint_start,
                    self.joint_material_k,
                    self.joint_rod_rest_kb_local,
                    self.joint_rod_rest_twist,
                    state_out.body_q,
                    self.joint_dahl_eps_max,
                    self.joint_dahl_tau,
                    self.joint_sigma_prev,
                    self.joint_kappa_prev,
                    self.joint_dkappa_prev,
                ],
                dim=model.joint_count,
                block_dim=self._rigid_joint_block_dim,
                device=self.device,
            )

        if self._enable_rod_visco:
            wp.launch(
                kernel=update_rod_visco_history,
                inputs=[
                    dt,
                    model.joint_type,
                    model.joint_enabled,
                    model.joint_parent,
                    model.joint_child,
                    model.joint_X_p,
                    model.joint_X_c,
                    self.joint_rod_rest_kb_local,
                    self.joint_rod_rest_twist,
                    state_out.body_q,
                    self._joint_visco,
                    state_in.vbd.relaxation_history,
                    state_in.vbd.relaxation_twist_reference,
                    self._joint_visco_step,
                ],
                outputs=[
                    state_out.vbd.relaxation_history,
                    state_out.vbd.relaxation_twist_reference,
                ],
                dim=model.joint_count,
                block_dim=self._rigid_joint_block_dim,
                device=self.device,
            )
        elif self._has_rod_visco_history and state_in is not state_out:
            # An elastic step preserves reserved history across State swaps.
            wp.copy(state_out.vbd.relaxation_history, state_in.vbd.relaxation_history)
            wp.copy(state_out.vbd.relaxation_twist_reference, state_in.vbd.relaxation_twist_reference)

    def _default_collision_frequency_type(self, slot: SolverBase.CollisionSlot) -> SolverBase.CollisionFrequencyType:
        """Resolve ``AUTO``: ``PRE_POST_INIT`` for enabled self-contact and rigid DAT, else the base default."""
        Frequency = SolverBase.CollisionFrequencyType
        if slot == SolverBase.CollisionSlot.SOFT_SELF_CONTACT and self.particle_enable_self_contact:
            return Frequency.PRE_POST_INIT
        if slot == SolverBase.CollisionSlot.RIGID and self.rigid_soft_enable_dat:
            # Symmetric to the self-contact slot: rigid DAT references reset at each
            # detection, so AUTO detects before and right after initialization.
            return Frequency.PRE_POST_INIT
        return super()._default_collision_frequency_type(slot)

    def _rigid_iterate_view(self, state_in: State, state_out: State) -> State:
        """A State aliasing the mid-solve iterate arrays for collision detection.

        No arrays are copied: internal rigid iterations update
        ``state_in.body_q`` in place, externally integrated rigid bodies are
        supplied through ``state_out``. Particle VBD updates ``state_in.particle_q``
        in place; ``state_out`` is only synchronized at the end of each iteration.
        """
        view = State()
        if self.integrate_with_external_rigid_solver:
            view.body_q = state_out.body_q
            view.body_qd = state_out.body_qd
        else:
            view.body_q = state_in.body_q
            view.body_qd = state_in.body_qd
        view.particle_q = state_in.particle_q
        view.particle_qd = state_in.particle_qd
        return view

    def _resolve_self_contact_schedule(self) -> tuple[SolverBase.CollisionFrequencyType, int]:
        """Resolve the soft self-contact slot to its effective mode and frequency."""
        slot = SolverBase.CollisionSlot.SOFT_SELF_CONTACT
        return self._resolved_collision_frequency_type(slot), self._collision_frequency[slot]

    def _self_contact_is_due(self, iter_num: int) -> bool:
        """Return whether iterative soft self-contact detection is due before this iteration."""
        Frequency = SolverBase.CollisionFrequencyType
        return (
            self._self_contact_mode_this_step == Frequency.ITERATIONS
            and (iter_num + 1) % self._self_contact_freq_this_step == 0
        )

    def _rigid_collision_is_due(self, iter_num: int) -> bool:
        """Return whether iterative rigid collision detection is due before this iteration."""
        Frequency = SolverBase.CollisionFrequencyType
        return self._rigid_mode_this_step == Frequency.ITERATIONS and (iter_num + 1) % self._rigid_freq_this_step == 0

    def _collision_detection_due(self, phase_modes: tuple[SolverBase.CollisionFrequencyType, ...]) -> tuple[bool, bool]:
        """Return whether the rigid and the soft self-contact detectors are due for a schedule phase."""
        rigid_due = self.collision_pipeline is not None and self._rigid_mode_this_step in phase_modes
        soft_due = self.particle_enable_self_contact and self._self_contact_mode_this_step in phase_modes
        return rigid_due, soft_due

    def _pre_initialization_detection(self, state_in: State, dt: float) -> bool:
        """Run the detectors scheduled before initialization on the step's input state.

        Returns whether the rigid detector ran, in which case initialization must
        rebuild the rigid contact state from the refreshed contacts.
        """
        Frequency = SolverBase.CollisionFrequencyType
        rigid_due, soft_due = self._collision_detection_due(
            (Frequency.PRE_INIT, Frequency.PRE_POST_INIT, Frequency.ITERATIONS)
        )
        if rigid_due or soft_due:
            self._refresh_collision_sets(state_in, dt, run_rigid_collision=rigid_due, run_soft_self_collision=soft_due)
        return rigid_due

    def _mid_step_detection(
        self,
        state_in: State,
        state_out: State,
        contacts: Contacts | None,
        dt: float,
        *,
        rigid_due: bool,
        soft_due: bool,
        preserve_history: bool,
    ) -> None:
        """Detect from the current rigid iterate and rebuild the rigid contact state.

        Shared by the post-initialization pass and the in-iteration passes. The latter,
        and the former when contact history is enabled, set ``preserve_history``: the
        current contact state is snapshotted before the pipeline refresh so the
        in-flight ALM multipliers survive it through contact matching.
        """
        if not (rigid_due or soft_due):
            return
        collision_state = self._rigid_iterate_view(state_in, state_out)
        if rigid_due and preserve_history:
            self._snapshot_rigid_contact_history(contacts, force=True)
        self._refresh_collision_sets(
            collision_state, dt, run_rigid_collision=rigid_due, run_soft_self_collision=soft_due
        )
        if rigid_due:
            self._refresh_rigid_contact_state(contacts, refresh=True, restore_history=preserve_history)
            self._step_body_body_contact_frame(contacts, collision_state.body_q, dt, 1.0, mid_step=True)
            self._refresh_body_particle_contact_state(contacts, refresh=True)

    def _validate_dat_collision_schedules(self) -> None:
        """Require active DAT families to have usable, mutually consistent schedules."""
        Frequency = SolverBase.CollisionFrequencyType
        if self.rigid_soft_enable_dat and self._rigid_mode_this_step == Frequency.NONE:
            raise ValueError(
                "rigid_soft_enable_dat requires an active rigid collision schedule: "
                "set the RIGID slot to PRE_INIT, PRE_POST_INIT, or ITERATIONS, not NONE."
            )
        if self.particle_enable_self_contact and self._self_contact_mode_this_step == Frequency.NONE:
            raise ValueError(
                "particle_enable_self_contact requires an active soft self-collision schedule: "
                "set the SOFT_SELF_CONTACT slot to PRE_INIT, PRE_POST_INIT, or ITERATIONS, not NONE."
            )
        schedules_match = self._rigid_mode_this_step == self._self_contact_mode_this_step and (
            self._rigid_mode_this_step != Frequency.ITERATIONS
            or self._rigid_freq_this_step == self._self_contact_freq_this_step
        )
        if self.rigid_soft_enable_dat and self.particle_enable_self_contact and not schedules_match:
            raise ValueError(
                "rigid-soft DAT and self-contact DAT share one motion reference and require "
                "equivalent RIGID and SOFT_SELF_CONTACT schedules (same type; same frequency for ITERATIONS)."
            )

    def _collision_detection_penetration_free(self, current_state: State, *, reset_reference: bool = True):
        # particle_displacements is based on pos_prev_collision_detection
        # so reset them every time we do collision detection
        if reset_reference:
            self.pos_prev_collision_detection.assign(current_state.particle_q)
            self.particle_displacements.zero_()

        if self.collision_pipeline is not None:
            self.collision_pipeline._detect_soft_self_contact(current_state.particle_q, self._pipeline_contacts)
        else:
            self.trimesh_collision_detector.refit(current_state.particle_q)
            self.trimesh_collision_detector.vertex_triangle_collision_detection(
                self._self_contact_query_radius,
                min_query_radius=self.particle_rest_shape_contact_exclusion_radius,
                min_distance_filtering_ref_pos=self.particle_q_rest,
            )
            self.trimesh_collision_detector.edge_edge_collision_detection(
                self._self_contact_query_radius,
                min_query_radius=self.particle_rest_shape_contact_exclusion_radius,
                min_distance_filtering_ref_pos=self.particle_q_rest,
            )

        if self._self_contact_gather is not None:
            self._self_contact_gather.refresh()

    def rebuild_bvh(self, state: State):
        """This function will rebuild the BVHs used for detecting self-contacts using the input `state`.

        When the simulated object deforms significantly, simply refitting the BVH can lead to deterioration of the BVH's
        quality. In these cases, rebuilding the entire tree is necessary to achieve better querying efficiency.

        Args:
            state:  The state whose particle positions (:attr:`~newton.State.particle_q`) will be used for rebuilding the BVHs.
        """
        if self.particle_enable_self_contact:
            if self.collision_pipeline is not None:
                self.collision_pipeline.refit_soft_self_contact_bvh(state.particle_q, rebuild=True)
            else:
                self.trimesh_collision_detector.rebuild(state.particle_q)
