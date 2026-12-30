# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.metadata as importlib_metadata
import logging
import math
import os
import re
import sys
import warnings
from array import array
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass, fields
from enum import IntEnum, IntFlag
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import warp as wp

from ...core._warnings import _external_warning_stacklevel
from ...core.types import MAXVAL, Axis, override, vec5, vec10
from ...exceptions import NewtonDeprecationWarning, NewtonWarning
from ...geometry import GeoType, Mesh, ParticleFlags, ShapeFlags
from ...geometry.inertia import _INERTIA_ABS_FLOOR
from ...geometry.sdf_planar_recovery import empty_mesh_recovery
from ...sim import (
    BodyFlags,
    Contacts,
    Control,
    JointTargetMode,
    JointType,
    Model,
    ModelBuilder,
    ModelFlags,
    State,
    StateFlags,
)
from ...sim.articulation import eval_fk
from ...sim.collide import _estimate_rigid_contact_max, _estimate_rigid_contact_max_per_world
from ...sim.contacts import GENERATION_SENTINEL as _GENERATION_SENTINEL
from ...sim.graph_coloring import color_graph, plot_graph
from ...utils import topological_sort
from ...utils.benchmark import event_scope
from ...utils.deprecation import warn_deprecation
from ...utils.import_utils import string_to_warp
from ..coupled.interface import CouplingEndpointKind, CouplingInterface
from ..solver import SolverBase
from . import dcmotor, flex, kernels, speculative
from .collision_masks import (
    MUJOCO_COLLISION_MASK_DOMAIN_UNSET,
    MUJOCO_COLLISION_MASK_UNSET,
    NEWTON_COLLISION_MASK_MAX_SHAPE_COUNT,
    compile_newton_collision_graph,
    compile_newton_collision_groups,
    mujoco_mask_to_signed,
    renumber_merged_collision_groups,
)
from .condim import finalize_condim, resolve_shape_condim, shapes_rolling_without_torsion, skip_imported_condim
from .constants import (
    DEFAULT_LIMIT_SOLREF,
    FLOAT64_EPS,
    KINEMATIC_LOCK_INERTIA_RATIO,
    MJ_MINMU,
    SOLREF_MODE_FORCE_SPACE,
    SOLREF_MODE_MJCF_DEFAULT,
    SOLREF_MODE_RAW,
)
from .enums import EqType as _EqType
from .enums import _ActuatorBiasType, _ActuatorDynamicsType, _ActuatorGainType
from .equality import (
    MJC_OBJ_BODY,
    MjcEqualityTargetKind,
    _register_equality_constraint_attributes,
    _register_equality_tendon_attributes,
)
from .geometry import (
    ShapeLayout,
    build_shape_layout,
    compile_layout_collision_masks,
    compile_static_collision_exceptions,
)
from .joint_springs import finalize_springref, finalize_stiffness
from .kernels import (
    TARGET_AXIS_SCALAR_PD,
    ConvertedContactSet,
    _sync_nacon_count,
    apply_mjc_body_f_kernel,
    apply_mjc_control_kernel,
    apply_mjc_free_joint_f_to_body_f_kernel,
    apply_mjc_particle_f_kernel,
    apply_mjc_qfrc_kernel,
    build_ref_q_kernel,
    capture_actuator_dampratio_kernel,
    collect_overflow_kernel,
    convert_mj_coords_to_warp_kernel,
    convert_mj_particles_to_warp_kernel,
    convert_newton_contacts_to_mjwarp_kernel,
    convert_qacc_from_mj_kernel,
    convert_qfrc_from_mj_kernel,
    convert_rigid_forces_from_mj_kernel,
    convert_solref,
    convert_warp_coords_to_mj_kernel,
    convert_warp_particles_to_mj_kernel,
    copy_actuator_moment_kernel,
    copy_qpos_and_detect_tree_change_kernel,
    create_convert_mjw_contacts_to_newton_kernel,
    create_inverse_shape_mapping_kernel,
    create_update_derived_pair_properties_kernel,
    eval_mujoco_coupling_effective_mass_block_kernel,
    eval_mujoco_coupling_effective_mass_kernel,
    eval_mujoco_coupling_gravity_acceleration_kernel,
    frictionloss_force_from_efc_kernel,
    hinge_connect_anchor,
    mass_matrix_diagonal_kernel,
    push_inputs_to_mjwarp_kernel,
    repeat_array_kernel,
    reset_joint_state_kernel,
    reset_particle_state_kernel,
    reset_sleeping_state_kernel,
    reset_world_buffers_kernel,
    resolve_actuator_dampratio_invweight_kernel,
    resolve_actuator_dampratio_kernel,
    restore_sleeping_state_kernel,
    solver_residual_kernel,
    sync_ball_qpos_spring_kernel,
    sync_qpos0_kernel,
    sync_site_xposes_kernel,
    sync_static_geom_xposes_kernel,
    update_actuator_properties_kernel,
    update_axis_properties_kernel,
    update_body_gravcomp_kernel,
    update_body_inertia_kernel,
    update_body_mass_ipos_kernel,
    update_connect_constraint_anchors_kernel,
    update_connect_constraint_rel_xform_at_qref_kernel,
    update_dof_armature_kernel,
    update_dof_force_properties_kernel,
    update_eq_data_and_active_kernel,
    update_eq_properties_kernel,
    update_geom_properties_kernel,
    update_jnt_properties_kernel,
    update_jnt_reference_kernel,
    update_jnt_solref_from_invweight0_kernel,
    update_joint_limit_solref_mode_kernel,
    update_joint_mimic_eq_data_kernel,
    update_joint_transforms_kernel,
    update_jointless_body_transforms_kernel,
    update_kinematic_weld_active_kernel,
    update_kinematic_weld_reference_kernel,
    update_mocap_geom_surfacevel_kernel,
    update_model_properties_kernel,
    update_pair_properties_kernel,
    update_site_properties_kernel,
    update_solver_options_kernel,
    update_tendon_limit_gains_kernel,
    update_tendon_properties_kernel,
    update_xfrc_gravity_correction_kernel,
    wake_changed_trees_kernel,
)
from .utils import import_mujoco_module, solref_invalid_mask

if TYPE_CHECKING:
    from mujoco import MjData, MjModel
    from mujoco_warp import Data as MjWarpData
    from mujoco_warp import Model as MjWarpModel
else:
    MjModel = object
    MjData = object
    MjWarpModel = object
    MjWarpData = object

logger = logging.getLogger(__name__)

AttributeAssignment = Model.AttributeAssignment
AttributeFrequency = Model.AttributeFrequency


def _equality_constraint_count(model: Model) -> int:
    """Number of MuJoCo equality rows; models that never registered them have none."""
    return int(getattr(getattr(model, "mujoco", None), "equality_constraint_count", 0) or 0)


def _unique_name(label: str, used: set[str]) -> str:
    """Return ``label`` or ``label_<n>``, the first name not in ``used``, and add it to ``used``."""
    name, suffix = label, 1
    while name in used:
        name = f"{label}_{suffix}"
        suffix += 1
    used.add(name)
    return name


def _remap_actuator_trnid(values: list[Any], context: dict[str, Any]) -> list[Any]:
    """Remap heterogeneous MuJoCo actuator targets during builder composition.

    ``actuator_trnid`` holds joint-DOF, tendon, site, or body indices depending on
    each row's ``actuator_trntype``, so a single ``references`` offset cannot remap
    it. Builder replication calls this once per copied builder, so rows are
    decoded and re-encoded in bulk.
    """
    count = len(values)
    trntype_attr = context["builder"].custom_attributes.get("mujoco:actuator_trntype")
    if count == 0 or trntype_attr is None:
        return values

    entity_offsets = context["entity_offsets"]
    dof_offsets = (entity_offsets["joint_dof"], 0)
    shape_offsets = (entity_offsets["shape"], entity_offsets["shape"])
    trn_type = SolverMuJoCo.TrnType
    offsets_by_trntype = {
        trn_type.JOINT: dof_offsets,
        trn_type.JOINT_IN_PARENT: dof_offsets,
        trn_type.TENDON: (context["custom_frequency_offsets"].get("mujoco:tendon", 0), 0),
        trn_type.SITE: shape_offsets,
        trn_type.BODY: (entity_offsets["body"], 0),
        trn_type.SLIDERCRANK: shape_offsets,
    }

    vec2i = wp.vec2i
    if all(type(value) is vec2i for value in values):
        # Warp vectors are ctypes arrays; decode their bytes in bulk.
        targets = array("i", b"".join(map(bytes, values)))
    else:
        targets = array("i")
        for value in values:
            targets.extend((-1, -1) if value is None else (int(value[0]), int(value[1])))

    authored_trntypes = trntype_attr.values or []
    is_sparse = isinstance(authored_trntypes, dict)
    authored_count = len(authored_trntypes)
    default_trntype = trntype_attr.default
    for i, row in enumerate(context["row_indices"]):
        if is_sparse:
            trntype = authored_trntypes.get(row)
        else:
            trntype = authored_trntypes[row] if row < authored_count else None
        primary_offset, secondary_offset = offsets_by_trntype.get(
            int(default_trntype if trntype is None else trntype), (0, 0)
        )
        if primary_offset and targets[2 * i] >= 0:
            targets[2 * i] += primary_offset
        if secondary_offset and targets[2 * i + 1] >= 0:
            targets[2 * i + 1] += secondary_offset

    # Build all vectors from one buffer, as wp.array.list() does, instead of
    # constructing each vector separately.
    result = list((vec2i * count).from_buffer_copy(targets))
    return [None if value is None else target for value, target in zip(values, result, strict=True)]


def _required_specifier(package: str, requirements: Iterable[str]) -> str | None:
    pattern = re.compile(rf"^{re.escape(package)}(?=[<>=!~])([^;]+)")
    for requirement in requirements:
        match = pattern.match(requirement)
        if match:
            return match.group(1).strip().replace(" ", "")
    return None


def _warn_if_mujoco_versions_mismatch(mujoco: Any, mujoco_warp: Any) -> None:
    try:
        metadata_text = importlib_metadata.distribution("newton").read_text("METADATA")
    except importlib_metadata.PackageNotFoundError:
        return
    if metadata_text is None:
        return

    requirements = [
        line.removeprefix("Requires-Dist:").strip()
        for line in metadata_text.splitlines()
        if line.startswith("Requires-Dist:")
    ]

    mismatches = []
    for package, module in (("mujoco-core", mujoco), ("mujoco-warp", mujoco_warp)):
        specifier = _required_specifier(package, requirements)
        installed_version = _installed_version(package, module)
        if specifier and installed_version and not _version_satisfies(installed_version, specifier):
            mismatches.append(f"{package}=={installed_version} (requires {specifier})")

    if mismatches:
        warnings.warn(
            "MuJoCo dependency version mismatch with Newton's declared requirements: "
            + "; ".join(mismatches)
            + '. Reinstall Newton dependencies, for example `uv pip install -e ".[examples]"`.',
            NewtonWarning,
            stacklevel=3,
        )


def _installed_version(package: str, module: Any) -> str | None:
    # The legacy ``mujoco`` distribution installs over the files of ``mujoco-core``, whose metadata stays behind.
    module_version = getattr(module, "__version__", None)
    if module_version is not None:
        return str(module_version)
    try:
        return importlib_metadata.version(package)
    except importlib_metadata.PackageNotFoundError:
        return None


def _version_satisfies(installed_version: str, specifier: str) -> bool:
    installed = _release(installed_version)
    if not installed:
        return True

    for required_version in re.findall(r">=\s*([0-9][^,;]*)", specifier):
        if _version_lt(installed, _release(required_version)):
            return False
    for required_version in re.findall(r"~=\s*([0-9][^,;]*)", specifier):
        required = _release(required_version)
        prefix_width = max(len(required) - 1, 1)
        if _version_lt(installed, required) or installed[:prefix_width] != required[:prefix_width]:
            return False
    return True


def _release(version: str) -> tuple[int, ...]:
    match = re.match(r"\d+(?:\.\d+)*", version)
    return tuple(int(component) for component in match.group(0).split(".")) if match else ()


def _version_lt(left: tuple[int, ...], right: tuple[int, ...]) -> bool:
    width = max(len(left), len(right))
    return left + (0,) * (width - len(left)) < right + (0,) * (width - len(right))


def _mujoco_warp_deterministic_modules() -> list[Any]:
    """Return loaded MJWarp implementation modules."""
    return [
        module for name, module in sys.modules.items() if name.startswith("mujoco_warp._src.") and module is not None
    ]


def _mesh_scale_key(mesh: Mesh, scale: np.ndarray) -> tuple[int, tuple[float, float, float], int]:
    return hash(mesh), tuple(float(s) for s in scale), mesh.maxhullvert


def _mujoco_mesh_vertices_are_planar(
    vertices: np.ndarray, extent_axis: np.ndarray | None = None, eps: float = 1.0e-6
) -> bool:
    if len(vertices) < 3:
        return False

    vertices = np.asarray(vertices)
    if extent_axis is None:
        extent_axis = vertices.max(axis=0) - vertices.min(axis=0)
    extent_axis = np.asarray(extent_axis)
    tolerance = eps * max(float(np.linalg.norm(extent_axis)), eps)
    if np.all(extent_axis <= tolerance):
        return True
    if np.any(extent_axis <= tolerance):
        return True

    if len(vertices) > 64:
        sample_indices = np.linspace(0, len(vertices) - 1, 64, dtype=np.int32)
        if not _points_are_planar(vertices[sample_indices], tolerance):
            return False

    return _points_are_planar(vertices, tolerance)


def _points_are_planar(points: np.ndarray, tolerance: float) -> bool:
    p0 = points[0]
    offsets = points - p0
    distances_from_p0 = np.linalg.norm(offsets, axis=1)
    p1 = int(np.argmax(distances_from_p0))
    line_length = distances_from_p0[p1]
    if line_length <= tolerance:
        return True

    line = points[p1] - p0
    cross = np.cross(offsets, line)
    cross_lengths = np.linalg.norm(cross, axis=1)
    p2 = int(np.argmax(cross_lengths))
    normal_length = cross_lengths[p2]
    if normal_length <= tolerance * line_length:
        return True

    normal = cross[p2] / normal_length
    plane_distances = np.abs(offsets @ normal)
    return bool(np.all(plane_distances <= tolerance))


def _make_nonplanar_mujoco_mesh(
    vertices: np.ndarray,
    indices: np.ndarray,
    maxhullvert: int,
    extent_axis: np.ndarray | None = None,
    eps: float = 1.0e-6,
) -> tuple[np.ndarray, np.ndarray, int]:
    vertices = np.asarray(vertices).reshape(-1, 3)
    indices = np.asarray(indices, dtype=np.int32).flatten()
    if len(vertices) < 3 or indices.size < 3 or indices.size % 3 != 0:
        raise ValueError("Unable to build a temporary non-planar MuJoCo mesh from invalid mesh data")

    if extent_axis is None:
        extent_axis = vertices.max(axis=0) - vertices.min(axis=0)
    extent_axis = np.asarray(extent_axis)
    extent = float(np.linalg.norm(extent_axis))
    edge_tolerance = eps * max(extent, eps)
    axis = int(np.argmin(extent_axis))
    if extent_axis[axis] <= edge_tolerance:
        normal = np.zeros(3, dtype=np.float64)
        normal[axis] = 1.0
    else:
        vertices64 = np.asarray(vertices, dtype=np.float64)
        centered = vertices64 - vertices64.mean(axis=0)
        _, singular_values, vh = np.linalg.svd(centered, full_matrices=True)
        largest = float(singular_values[0]) if singular_values.size else 0.0
        if int(np.count_nonzero(singular_values > eps * max(largest, eps))) >= 3:
            return vertices, indices, maxhullvert

        normal = vh[-1]
        normal_length = np.linalg.norm(normal)
        if normal_length <= eps:
            raise ValueError("Unable to build a temporary non-planar MuJoCo mesh from coincident vertices")
        normal /= normal_length

    apex = vertices.mean(axis=0, dtype=np.float64) + normal * max(1.0e-3, 1.0e-3 * extent)

    edge = None
    for tri in indices.reshape(-1, 3):
        for edge_indices in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            a, b = int(edge_indices[0]), int(edge_indices[1])
            if np.linalg.norm(vertices[a] - vertices[b]) > edge_tolerance:
                edge = (a, b)
                break
        if edge is not None:
            break
    if edge is None:
        raise ValueError("Unable to build a temporary non-planar MuJoCo mesh without a non-degenerate edge")

    apex_index = len(vertices)
    inflated_vertices = np.vstack((vertices, apex))
    inflated_indices = np.concatenate((indices, np.array([edge[0], edge[1], apex_index], dtype=np.int32)))
    return inflated_vertices, inflated_indices, max(maxhullvert, 4)


def _mujoco_accepted_inertia(inertia: np.ndarray) -> np.ndarray:
    """Return ``inertia`` with principal moments that pass MuJoCo's exact ``A + B >= C`` check."""
    # MuJoCo reads only the upper triangle that fullinertia exports, and finds the moments with mju_eig3. Do the same.
    upper = np.triu(inertia.astype(np.float64))
    symmetric = upper + np.triu(upper, 1).T
    moments, axes, axes_quat = np.zeros(3), np.zeros(9), np.zeros(4)
    mujoco = import_mujoco_module()
    mujoco.mju_eig3(moments, axes, axes_quat, symmetric.flatten())
    largest, middle, smallest = moments
    excess = largest - middle - smallest
    # Newton's validation accepts an excess up to `tolerance`. It checks float32 moments, so the exact excess it
    # keeps reaches about 2 tolerances. Fixing up to 4 leaves a margin. Larger excesses stay errors.
    # The model does not keep ModelBuilder.inertia_absolute_tolerance, so this uses its default.
    rounding = np.finfo(np.float32).eps * largest
    tolerance = max(rounding, _INERTIA_ABS_FLOOR)
    # A moment MuJoCo rejects as too small is not a rounding miss, so it stays an error.
    if smallest > mujoco.mjMINVAL and middle + smallest < largest and excess <= 4.0 * tolerance:
        # Adding s to every moment shrinks C - A - B by s. The extra eps * C covers MuJoCo's rounding.
        return inertia + (excess + rounding) * np.eye(3)
    return inertia


def _has_mass_and_inertia(
    body_mass: np.ndarray, body_inertia: np.ndarray, world_count: int, template_bodies: int
) -> np.ndarray:
    """Whether each world's template body has a mass and a positive definite inertia, shape (worlds, bodies)."""
    n = world_count * template_bodies
    mass = body_mass[:n].reshape(world_count, template_bodies)
    inertia = body_inertia[:n].reshape(world_count, template_bodies, 3, 3)
    has_mass = mass > FLOAT64_EPS
    positive = np.zeros_like(has_mass)
    # Only massive bodies' inertias matter, and replicated worlds share them: reuse world 0's check where they match.
    shared = has_mass & np.all(inertia == inertia[:1], axis=(2, 3))
    columns = np.flatnonzero(shared.any(axis=0))
    if columns.size:
        template = np.zeros(template_bodies, dtype=bool)
        template[columns] = np.linalg.eigvalsh(inertia[0, columns]).min(axis=1) > FLOAT64_EPS
        positive[shared] = np.broadcast_to(template, positive.shape)[shared]
    own = has_mass & ~shared
    if own.any():
        positive[own] = np.linalg.eigvalsh(inertia[own]).min(axis=1) > FLOAT64_EPS
    return positive


# MuJoCo Warp model fields allocated with one entry per world (instead of a
# single shared entry) when ``separate_worlds`` is enabled. Passed to
# ``mujoco_warp.put_model`` via ``batch_sizes`` so per-world values can be
# written by ``notify_model_changed``.
_MJW_BATCHED_MODEL_FIELDS = (
    "qpos0",
    "qpos_spring",
    "body_pos",
    "body_quat",
    "body_ipos",
    "body_iquat",
    "body_mass",
    "body_subtreemass",  # Derived from body_mass, computed by set_const_fixed
    "body_inertia",
    "body_invweight0",  # Derived from inertia, computed by set_const_0
    "body_gravcomp",
    "jnt_solref",
    "jnt_solimp",
    "jnt_pos",
    "jnt_axis",
    "jnt_stiffness",
    "jnt_range",
    "jnt_actfrcrange",  # joint-level actuator force range (effort limit)
    "jnt_margin",  # corresponds to newton custom attribute "limit_margin"
    "dof_armature",
    "dof_damping",
    "dof_invweight0",  # Derived from inertia, computed by set_const_0
    "dof_frictionloss",
    "dof_solimp",
    "dof_solref",
    # "geom_matid",
    "geom_solref",
    "geom_solimp",
    "geom_size",
    "geom_aabb",
    "geom_rbound",
    "geom_pos",
    "geom_quat",
    "geom_friction",
    "geom_margin",
    "geom_gap",
    # "geom_rgba",
    "site_pos",
    "site_quat",
    "site_size",
    # "cam_pos",
    # "cam_quat",
    # "cam_poscom0",
    # "cam_pos0",
    # "cam_mat0",
    # "light_pos",
    # "light_dir",
    # "light_poscom0",
    # "light_pos0",
    "eq_solref",
    "eq_solimp",
    "eq_data",
    "actuator_gainprm",
    "actuator_biasprm",
    "actuator_dynprm",
    "actuator_ctrlrange",
    "actuator_forcerange",
    "actuator_actrange",
    "actuator_gear",
    "actuator_cranklength",
    "actuator_acc0",
    "actuator_lengthrange",
    "pair_solref",
    "pair_solreffriction",
    "pair_solimp",
    "pair_margin",
    "pair_gap",
    "pair_friction",
    "tendon_solref_lim",
    "tendon_solimp_lim",
    "tendon_solref_fri",
    "tendon_solimp_fri",
    "tendon_range",
    "tendon_actfrcrange",
    "tendon_margin",
    "tendon_stiffness",
    "tendon_damping",
    "tendon_armature",
    "tendon_frictionloss",
    "tendon_lengthspring",
    "tendon_length0",  # Derived from tendon config, computed by set_const_0
    "tendon_invweight0",  # Derived from inertia, computed by set_const_0
    # "mat_rgba",
)

_JOINT_STATE_FLAGS = int(StateFlags.JOINT_Q | StateFlags.JOINT_QD)
_PARTICLE_STATE_FLAGS = int(StateFlags.PARTICLE_Q | StateFlags.PARTICLE_QD)
_FORCE_FLAGS = int(StateFlags.BODY_F | StateFlags.PARTICLE_F | StateFlags.JOINT_F)

_UPDATE_DATA_INTERVAL_DEPRECATION_MSG = (
    "SolverMuJoCo update_data_interval is deprecated in Newton 1.8 and will be removed; "
    "MuJoCo data will then be synchronized from the input state on every step. "
    "Remove its use to adopt that behavior now."
)


def _max_contact_row_dofs(mj_model) -> int:
    """Return an upper bound on the DOFs a contact between any two bodies involves."""
    if mj_model.nv == 0:
        return 0
    chain_dofs = np.zeros(mj_model.nbody, dtype=np.int64)
    # MuJoCo orders parents before children.
    for body in range(1, mj_model.nbody):
        chain_dofs[body] = chain_dofs[mj_model.body_parentid[body]] + mj_model.body_dofnum[body]
    longest = np.sort(chain_dofs)[-2:].sum()
    return int(min(longest, mj_model.nv))


_GEOM_SOLMIX_DEPRECATION_MSG = (
    "The mujoco:geom_solmix custom attribute is deprecated in Newton 1.9 and will be removed; "
    "MuJoCo 4.1 removed per-geom solmix, so SolverMuJoCo ignores it and weights both geoms of an "
    "equal-priority contact equally. Use mujoco:geom_priority to let one geom's parameters win."
)
_NVMAX_DEPRECATION_MSG = (
    "SolverMuJoCo nvmax is deprecated in Newton 1.10 and ignored; MuJoCo Warp solves only the awake "
    "islands of sleeping worlds and needs no active-DOF capacity. Remove its use."
)
_SDF_INITPOINTS_DEPRECATION_MSG = (
    "SolverMuJoCo sdf_initpoints and the mujoco:sdf_initpoints custom attribute are deprecated in "
    "Newton 1.10 and ignored, as MuJoCo 4.2 ignores sdf_initpoints. Remove their use."
)

_SEPARATE_WORLDS_DEPRECATION_MSG = (
    "SolverMuJoCo separate_worlds is deprecated in Newton 1.9 and will be removed; "
    "multi-world models always map each world to its own MuJoCo world. Remove its use. "
    "Stepping only the first world of a multi-world model with use_mujoco_cpu=True "
    "has no replacement; build a single-world model instead."
)


class SolverMuJoCo(SolverBase, CouplingInterface):
    """
    This solver provides an interface to simulate physics using the `MuJoCo <https://github.com/google-deepmind/mujoco>`_ physics engine,
    optimized with GPU acceleration through `mujoco_warp <https://github.com/google-deepmind/mujoco_warp>`_. It supports both MuJoCo and
    mujoco_warp backends, enabling efficient simulation of articulated systems with
    contacts and constraints.

    .. note::

        - This solver requires `mujoco_warp`_ and its dependencies to be installed.
        - For installation instructions, see the `mujoco_warp`_ repository.
        - ``shape_collision_radius`` from Newton models is not used by MuJoCo. Instead, MuJoCo computes
          bounding sphere radii (``geom_rbound``) internally based on the geometry definition.
        - :attr:`~newton.Model.body_gravity_scale` ``s`` is applied as the force ``m * (s - 1) * g`` at the
          body's center of mass, added to ``State.body_f`` in MuJoCo's ``xfrc_applied``, so ``BODY_PARENT_F``
          excludes the removed weight as in the other solvers. :meth:`notify_model_changed` updates that force,
          so steps that reuse the previous forces (see ``state_in_flags`` in :meth:`step`) apply the new scale,
          mass and gravity. ``qfrc_bias`` keeps the unscaled gravity.
          ``mujoco:gravcomp`` compensates the scaled gravity: MuJoCo gets ``s * gravcomp``, and the body
          accelerates at ``s * (1 - gravcomp) * g`` while MuJoCo applies that compensation, that is, unless it is
          clamped or the ``spring`` and ``damper`` flags are both disabled. A body with a scale
          other than ``1`` stays awake with MuJoCo sleeping, since its ``xfrc_applied`` is nonzero.
          Native MuJoCo (``use_mujoco_cpu=True``) applies a negative ``s * gravcomp`` only when some body has a
          positive one; otherwise construction and :meth:`notify_model_changed` raise :class:`NotImplementedError`.

    Joint support:
        - Supported joint types: PRISMATIC, REVOLUTE, BALL, FIXED, FREE, D6.
          DISTANCE and ROD joints are not supported.
        - :attr:`~newton.Model.joint_armature`, :attr:`~newton.Model.joint_friction`,
          :attr:`~newton.Model.joint_effort_limit`, :attr:`~newton.Model.joint_limit_ke`/:attr:`~newton.Model.joint_limit_kd`,
          :attr:`~newton.Model.joint_target_ke`/:attr:`~newton.Model.joint_target_kd`,
          :attr:`~newton.Model.joint_target_mode`, and :attr:`~newton.Control.joint_f` are supported.
        - Equality constraints (CONNECT, WELD, JOINT) and mimic relationships
          between REVOLUTE, PRISMATIC, or D6 joints are supported.
        - :attr:`~newton.Model.joint_velocity_limit` and :attr:`~newton.Model.joint_enabled`
          are not supported.

        See :ref:`Joint feature support` for the full comparison across solvers.

    Example
    -------

    .. code-block:: python

        solver = newton.solvers.SolverMuJoCo(model)

        # simulation loop
        for i in range(100):
            solver.step(state_in, state_out, control, contacts, dt)
            state_in, state_out = state_out, state_in

    Debugging
    ---------

    To debug the SolverMuJoCo, you can save the MuJoCo model that is created from the :class:`newton.Model` in the constructor of the SolverMuJoCo:

    .. code-block:: python

        solver = newton.solvers.SolverMuJoCo(model, save_to_mjcf="model.xml")

    This will save the MuJoCo model as an MJCF file, which can be opened in the MuJoCo simulator.

    To inspect the converted model in MuJoCo's own viewer while it is simulated, see :ref:`mujoco-viewer`.
    """

    class ObservableKind(SolverBase.ObservableKind):
        """Standard and MuJoCo-specific observable kinds.

        Inherits all standard names from :class:`SolverBase.ObservableKind`.
        Backend support is reported by :attr:`SolverMuJoCo.supported_observables`.

        See :ref:`solver_observables` for solver-specific kinds and backend support.

        .. experimental::
        """

        QFRC_ACTUATOR = "qfrc_actuator"
        """Actuator forces in Newton generalized-coordinate order."""

        QFRC_BIAS = "qfrc_bias"
        """Coriolis, centrifugal and gravity forces ``C(q, qd)`` in Newton generalized-coordinate order."""

        QFRC_CONSTRAINT = "qfrc_constraint"
        """Constraint forces in Newton generalized-coordinate order, including DOF friction loss."""

        QFRC_FRICTIONLOSS = "qfrc_frictionloss"
        """DOF friction-loss constraint forces in Newton generalized-coordinate order."""

        QACC_SMOOTH = "qacc_smooth"
        """Pre-constraint joint accelerations in Newton generalized-coordinate order.

        MuJoCo Warp only, not with RK4 or sleeping, and only with ``run_qacc_smooth=True``.
        """

        OVERFLOW = "overflow"
        """Per-world capacity-overflow bitmask for the most recent step; see :ref:`mujoco_overflow_observable`."""

    @dataclass(eq=False)
    class Observables(SolverBase.Observables):
        """Standard and MuJoCo-specific observable arrays.

        When ``use_mujoco_contacts=True``, size contact storage using
        :meth:`SolverMuJoCo.get_max_contact_count`. Otherwise, use the collision
        pipeline's contact storage.

        See :ref:`solver_observables` for allocation, backend limitations, and examples.

        .. experimental::
            The solver observable API may change without prior notice.
        """

        qfrc_actuator: wp.array[wp.float32] | None = SolverBase.Observables.field(  # noqa: RUF009
            dtype=wp.float32,
            frequency=AttributeFrequency.JOINT_DOF,
        )
        """Actuator forces [N or N·m], shape ``(joint_dof_count,)``."""

        qfrc_bias: wp.array[wp.float32] | None = SolverBase.Observables.field(  # noqa: RUF009
            dtype=wp.float32,
            frequency=AttributeFrequency.JOINT_DOF,
        )
        """Coriolis, centrifugal and gravity forces from MuJoCo's last force evaluation of the step [N or N·m], shape ``(joint_dof_count,)``.

        That is the start of the step, except for RK4, where it is the last stage.
        """

        qfrc_constraint: wp.array[wp.float32] | None = SolverBase.Observables.field(  # noqa: RUF009
            dtype=wp.float32,
            frequency=AttributeFrequency.JOINT_DOF,
        )
        """Constraint forces [N or N·m], shape ``(joint_dof_count,)``.

        From the same force evaluation as :attr:`qfrc_bias`.
        """

        qfrc_frictionloss: wp.array[wp.float32] | None = SolverBase.Observables.field(  # noqa: RUF009
            dtype=wp.float32,
            frequency=AttributeFrequency.JOINT_DOF,
        )
        """DOF friction-loss forces [N or N·m], shape ``(joint_dof_count,)``.

        Part of :attr:`qfrc_constraint`; ``qfrc_constraint - qfrc_frictionloss``
        is the constraint load on a DOF without its own friction. As in MuJoCo,
        the force opposes the DOF motion. From the same force evaluation as
        :attr:`qfrc_bias`.
        """

        qacc_smooth: wp.array[wp.float32] | None = SolverBase.Observables.field(  # noqa: RUF009
            dtype=wp.float32,
            frequency=AttributeFrequency.JOINT_DOF,
        )
        """Pre-constraint joint accelerations [m/s² or rad/s²], shape ``(joint_dof_count,)``.

        MuJoCo's ``qacc_smooth``: the acceleration from all forces except
        constraints, expressed as the time derivative of
        :attr:`State.joint_qd <newton.State.joint_qd>`. Evaluated at the input
        state of the step, so it is unavailable with RK4 and requires data
        synchronization on every step. MuJoCo Warp computes ``qacc_smooth`` only
        with ``run_qacc_smooth=True``, so the observable requires it. It is also
        unavailable with sleeping, which zeroes ``qacc_smooth`` of sleeping
        trees. DOFs of loop joints and kinematic bodies report zero.
        """

        overflow: wp.array[wp.int32] | None = SolverBase.Observables.field(  # noqa: RUF009
            dtype=wp.int32,
            frequency=AttributeFrequency.WORLD,
        )
        """Per-world capacity-overflow bitmask of :class:`SolverMuJoCo.OverflowBits` for the latest step, shape ``(world_count + 1,)``.

        Entries follow the Newton world whose options each MuJoCo world uses. A single
        MuJoCo world reports in entry ``0`` when world ``0`` owns bodies or flex particles,
        also if it simulates global entities too, and otherwise in the final entry, for global world
        ``-1``, as in models built without :meth:`~newton.ModelBuilder.begin_world`.
        Separate MuJoCo worlds leave the final entry zero.
        """

    class OverflowBits(IntFlag):
        """Bits of the per-world ``Observables.overflow`` bitmask.

        Bits 0-15 carry MuJoCo Warp's own ``mujoco_warp.OverflowType`` flags
        (``NEFC``, ``NJMAX_NNZ``, ``BROADPHASE``, ...). The members below are the
        bits Newton adds on top.

        See :ref:`mujoco_overflow_observable` for allocation, interpretation,
        backend support, and shared-buffer attribution.
        """

        CONTACT_PIPELINE = int(kernels.OVERFLOW_CONTACT_PIPELINE)
        """The Newton collision pipeline generated more contacts than ``rigid_contact_max``."""

        SOLVER_NCONMAX = int(kernels.OVERFLOW_SOLVER_NCONMAX)
        """Newton contacts exceeded MuJoCo Warp's ``nconmax`` capacity."""

    SUPPORTED_OBSERVABLES = frozenset(
        {
            SolverBase.ObservableKind.BODY_QDD,
            SolverBase.ObservableKind.BODY_PARENT_F,
            SolverBase.ObservableKind.CONTACT_F,
            SolverBase.ObservableKind.SOLVER_ITERATIONS,
            SolverBase.ObservableKind.SOLVER_RESIDUAL,
            ObservableKind.QFRC_ACTUATOR,
            ObservableKind.QFRC_BIAS,
            ObservableKind.QFRC_CONSTRAINT,
            ObservableKind.QFRC_FRICTIONLOSS,
            ObservableKind.QACC_SMOOTH,
            ObservableKind.OVERFLOW,
        }
    )

    @property
    def update_data_interval(self) -> int:
        """Steps between MuJoCo data synchronizations from the input state.

        .. deprecated:: 1.8
            Reading or assigning this attribute warns; data will always be
            synchronized on every step.
        """
        warnings.warn(_UPDATE_DATA_INTERVAL_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
        return self._update_data_interval

    @update_data_interval.setter
    def update_data_interval(self, value: int) -> None:
        warnings.warn(_UPDATE_DATA_INTERVAL_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
        self._update_data_interval = value

    @property
    def nvmax(self) -> int:
        """The ``nvmax`` value passed to the constructor, or the MuJoCo DOF count if none was.

        .. deprecated:: 1.10
            Reading or assigning this attribute warns; MuJoCo Warp ignores ``nvmax``.
        """
        warnings.warn(_NVMAX_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
        return self.mj_model.nv if self._nvmax is None else self._nvmax

    @nvmax.setter
    def nvmax(self, value: int | None) -> None:
        warnings.warn(_NVMAX_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
        self._nvmax = value

    @property
    def supported_observables(self):
        """Return observables available for the configured MuJoCo backend.

        See :ref:`solver_observables` for backend limitations.
        """
        kinds = super().supported_observables
        if not self.use_mujoco_cpu and (
            not self.mjw_model.opt.run_qacc_smooth
            or self.mjw_model.opt.integrator == self._mujoco.mjtIntegrator.mjINT_RK4
            or self.enable_sleeping
        ):
            # MuJoCo Warp skips qacc_smooth unless run_qacc_smooth=True, RK4
            # evaluates it at an intermediate stage whose state is not retained,
            # and sleeping trees get zero instead of their acceleration.
            kinds = kinds.difference({self.ObservableKind.QACC_SMOOTH})
        if not self._supports_solver_residual():
            kinds = kinds.difference({SolverBase.ObservableKind.SOLVER_RESIDUAL})
        if self.use_mujoco_cpu:
            kinds = kinds.difference({self.ObservableKind.OVERFLOW, self.ObservableKind.QACC_SMOOTH})
            if self.mj_model.opt.integrator not in (
                self._mujoco.mjtIntegrator.mjINT_EULER,
                self._mujoco.mjtIntegrator.mjINT_RK4,
                self._mujoco.mjtIntegrator.mjINT_IMPLICIT,
                self._mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
            ):
                # Body exports need mj_rnePostConstraint before qvel advances,
                # followed by an integrator callable from Python.
                return kinds.difference(
                    {
                        SolverBase.ObservableKind.BODY_QDD,
                        SolverBase.ObservableKind.BODY_PARENT_F,
                    }
                )
        return kinds

    def _supports_solver_residual(self) -> bool:
        """Whether ``SOLVER_RESIDUAL`` can be computed for this configuration.

        Limited to the integrators verified to leave ``qacc`` as the constraint solve returned it
        (Euler and implicitfast). Sleeping is excluded: the step in which a tree falls asleep zeroes its
        ``qacc`` after the constraint solve while its force arrays stay, so the residual of that step would
        be spurious. Noslip is excluded too: it rebuilds ``qacc`` from the updated constraint forces, so the expression measures force
        balance and not convergence of the solve.
        """
        if self.enable_sleeping:
            return False
        options = self.mj_model.opt if self.use_mujoco_cpu else self.mjw_model.opt
        if int(options.noslip_iterations) > 0:
            return False
        integrator = options.integrator
        return int(integrator) in (
            int(self._mujoco.mjtIntegrator.mjINT_EULER),
            int(self._mujoco.mjtIntegrator.mjINT_IMPLICITFAST),
        )

    def observables(
        self, kinds: Iterable[str], *, contacts: Contacts | None = None, requires_grad: bool | None = None
    ) -> SolverMuJoCo.Observables:
        """Allocate solver observables with compatible contact storage.

        Supply ``contacts`` when requesting contact-indexed fields; their
        capacities size the contact arrays.

        See :meth:`SolverBase.observables` for the shared allocation contract and
        errors, and :ref:`solver_observables` for usage and native collision setup.

        Raises:
            ValueError: If MuJoCo's contact export capacity exceeds the
                rigid contact capacity of ``contacts``.
        """
        with self._create_observables(kinds, contacts=contacts, requires_grad=requires_grad) as observables:
            if observables.contacts is not None:
                self._validate_native_contact_export(observables, observables.contacts)
            if (
                observables.is_requested(self.ObservableKind.QFRC_FRICTIONLOSS)
                and not self.use_mujoco_cpu
                and self._mjw_qfrc_frictionloss is None
            ):
                self._mjw_qfrc_frictionloss = wp.zeros_like(self.mjw_data.qfrc_constraint)
            if observables.is_requested(SolverBase.ObservableKind.SOLVER_RESIDUAL) and not self.use_mujoco_cpu:
                self._allocate_solver_residual_scratch()
            return observables

    def _update_solver_iterations_cpu(self, observables: SolverBase.Observables) -> None:
        """Write the iteration count of MuJoCo's C solver for the latest step (host evaluation)."""
        out = np.zeros(self.model.world_count + 1, dtype=np.int32)
        # MuJoCo reports one count per island when islands are active, and a single entry otherwise.
        niter = self.mj_data.solver_niter[: max(1, int(self.mj_data.nisland))]
        out[self.model.world_count if self._option_world < 0 else 0] = int(niter.max())
        observables.solver_iterations.assign(out)

    def _update_solver_iterations(self, observables: SolverBase.Observables) -> None:
        """Copy MuJoCo Warp's per-world constraint-solver iteration counts into ``observables.solver_iterations``."""
        # Report each MuJoCo world in the entry of the Newton world it simulates; a single
        # world that simulates global entities reports in the global entry (as for overflow).
        out = observables.solver_iterations
        out.zero_()
        if self._option_world < 0:
            world_count = self.model.world_count
            out = out[world_count : world_count + 1]
        wp.copy(out, self.mjw_data.solver_niter, count=self.mjw_data.nworld)

    def _require_solver_residual_support(self) -> None:
        """Raise if the options changed after allocation so that the residual is no longer supported.

        Called from :meth:`step` before the backend advances its data.
        """
        if not self._supports_solver_residual():
            raise ValueError(
                "SOLVER_RESIDUAL is unsupported for the current solver options (integrator other than Euler or "
                "implicitfast, noslip_iterations > 0, or sleeping); the options "
                "changed after the observables were allocated."
            )

    def _allocate_solver_residual_scratch(self) -> None:
        """Allocate the persistent scratch arrays of the residual evaluation (outside graph capture)."""
        if self._mjw_residual_m_qacc is None:
            self._mjw_residual_m_qacc = wp.zeros_like(self.mjw_data.qacc)

    def _update_solver_residual_cpu(self, observables: SolverBase.Observables) -> None:
        """Write the residual of :meth:`_update_solver_residual` for MuJoCo's C backend (host evaluation)."""
        m, d = self.mj_model, self.mj_data
        value = 0.0
        if m.nv > 0:
            m_qacc = np.zeros(m.nv)
            self._mujoco.mj_mulM(m, d, m_qacc, d.qacc)
            # Scale by the current trace of M, as MuJoCo Warp does (MuJoCo's C solver uses the constant
            # ``stat.meaninertia * nv`` instead, which differs for configuration-dependent mass matrices).
            trace = float(np.sum(d.M[m.M_rowadr + m.M_rownnz - 1]))
            value = float(np.linalg.norm(m_qacc - d.qfrc_smooth - d.qfrc_constraint)) / max(1.0e-15, trace)
            if not math.isfinite(value):
                value = math.inf
        out = np.zeros(self.model.world_count + 1, dtype=np.float32)
        out[self.model.world_count if self._option_world < 0 else 0] = value
        observables.solver_residual.assign(out)

    def _update_solver_residual(self, observables: SolverBase.Observables) -> None:
        """Write MuJoCo's constraint-solver residual of the latest step into ``observables.solver_residual``.

        Evaluated on the ``qacc`` returned by the constraint solve. MuJoCo Warp's implicit integrators advance
        with a separate array, so integration does not alter it.
        """
        data, model = self.mjw_data, self.mjw_model
        self._allocate_solver_residual_scratch()
        # Report each MuJoCo world in the entry of the Newton world it simulates; a single
        # world that simulates global entities reports in the global entry (as for overflow).
        residual_out = observables.solver_residual
        residual_out.zero_()
        if self._option_world < 0:
            world_count = self.model.world_count
            residual_out = residual_out[world_count : world_count + 1]
        nv = data.qacc.shape[1]
        if nv == 0:
            return
        self._mujoco_warp.mul_m(model, data, self._mjw_residual_m_qacc, data.qacc)
        wp.launch(
            solver_residual_kernel,
            dim=data.nworld,
            inputs=[
                nv,
                model.M_rowadr,
                model.M_rownnz,
                data.M,
                self._mjw_residual_m_qacc,
                data.qfrc_smooth,
                data.qfrc_constraint,
            ],
            outputs=[residual_out],
            device=self.model.device,
        )

    @override
    def _validate_native_contact_export(self, observables: SolverBase.Observables, contacts: Contacts) -> None:
        if (
            observables.is_requested(SolverBase.ObservableKind.CONTACT_F)
            and (self.use_mujoco_cpu or self.mjw_model.opt.run_collision_detection)
            and self.get_max_contact_count() > contacts.rigid_contact_max
        ):
            raise ValueError(
                f"MuJoCo contact capacity ({self.get_max_contact_count()}) exceeds Contacts capacity "
                f"({contacts.rigid_contact_max}). Construct CollisionPipeline with "
                "rigid_contact_max=solver.get_max_contact_count() before requesting contact observables."
            )

    EqType = _EqType
    """MuJoCo equality constraint type."""

    class CtrlSource(IntEnum):
        """Control source for MuJoCo actuators.

        Determines where an actuator gets its control input from:

        - :attr:`JOINT_TARGET`: Maps from Newton's :attr:`~newton.Control.joint_target_q`/:attr:`~newton.Control.joint_target_qd` arrays.
          Runtime edits to ``actuator_ctrlrange`` apply to these rows, as do edits to
          ``actuator_forcerange`` when ``actuator_has_forcerange`` is set. Runtime edits to their
          other ``mujoco:actuator_*`` parameters are ignored.
        - :attr:`CTRL_DIRECT`: Uses ``control.mujoco.ctrl`` directly (for MuJoCo-native control)
        """

        JOINT_TARGET = 0
        CTRL_DIRECT = 1

    # Only flags supported by Newton conversion and MuJoCo Warp; gravity and sleep use existing settings.
    _DISABLE_FLAGS = (
        "constraint",
        "equality",
        "frictionloss",
        "limit",
        "contact",
        "spring",
        "damper",
        "clampctrl",
        "warmstart",
        "actuation",
        "refsafe",
        "sensor",
        "eulerdamp",
        "nativeccd",
        "island",
        "multiccd",
    )
    _ENABLE_FLAGS = ("energy", "invdiscrete")
    _FLAG_DEFAULTS = dict.fromkeys(_DISABLE_FLAGS, True) | dict.fromkeys((*_ENABLE_FLAGS, "multiccd"), False)

    class CtrlType(IntEnum):
        """Control type for MuJoCo actuators.

        For :attr:`~newton.solvers.SolverMuJoCo.CtrlSource.JOINT_TARGET` mode, determines which target array to read from:

        - :attr:`POSITION`: Maps from :attr:`~newton.Control.joint_target_q`, syncs gains from
          :attr:`~newton.Model.joint_target_ke`. For :attr:`~newton.JointTargetMode.POSITION`-only actuators,
          also syncs damping from :attr:`~newton.Model.joint_target_kd`. For
          :attr:`~newton.JointTargetMode.POSITION_VELOCITY` mode, kd is handled by the separate velocity actuator.
        - :attr:`VELOCITY`: Maps from :attr:`~newton.Control.joint_target_qd`, syncs gains from :attr:`~newton.Model.joint_target_kd`
        - :attr:`GENERAL`: Used with :attr:`~newton.solvers.SolverMuJoCo.CtrlSource.CTRL_DIRECT` mode for motor/general actuators
        - :attr:`DCMOTOR`: Set by the MJCF importer and :func:`~newton.solvers.mujoco.add_actuator_dcmotor`
          for natively resolved DC-motor parameters.
          Use the helper or importer to populate the associated parameters. Runtime edits to ``actuator_gainprm``, ``actuator_biasprm``,
          ``actuator_dynprm``, and ``actuator_forcerange`` are ignored for these rows.
          Compiled MJCF and USD DC motors instead use :attr:`GENERAL` with ``actuator_gaintype`` set to DC motor.
        """

        POSITION = 0
        VELOCITY = 1
        GENERAL = 2
        DCMOTOR = 3

    class TrnType(IntEnum):
        """Transmission type values for MuJoCo actuators."""

        UNDEFINED = -1

        JOINT = 0
        JOINT_IN_PARENT = 1
        TENDON = 2
        SITE = 3
        BODY = 4
        SLIDERCRANK = 5

    class SleepPolicy(IntEnum):
        """Sleep policy for a MuJoCo kinematic tree."""

        AUTO = 0
        """Let the MuJoCo compiler choose whether the tree can sleep."""
        NEVER = 3
        """Prevent the tree from sleeping."""
        ALLOWED = 4
        """Allow the tree to sleep."""
        INIT = 5
        """Initialize the tree asleep."""

    # Class variables to cache the imported modules
    _mujoco = None
    _mujoco_warp = None
    _versions_checked = False
    _convert_mjw_contacts_to_newton_kernel = None

    @staticmethod
    def _tile_world_mapping(template: np.ndarray, nworld: int, stride: int) -> np.ndarray:
        """Expand a single-world template mapping across all worlds.

        Every world replicates the template, so entry ``i`` of world ``w`` refers to
        Newton entity ``template[i] + w * stride``. Negative template entries mean
        "unmapped" and stay -1 in every world.
        """
        template = np.asarray(template, dtype=np.int32)[None, :]
        offsets = (np.arange(nworld, dtype=np.int32) * stride)[:, None]
        return np.where(template >= 0, template + offsets, -1)

    @classmethod
    def import_mujoco(cls):
        """Import the MuJoCo Warp dependencies and cache them as class variables."""
        if cls._mujoco is None or cls._mujoco_warp is None:
            try:
                with warnings.catch_warnings():
                    # Set a filter to make all ImportWarnings "always" appear
                    # This is useful to debug import errors on Windows, for example
                    warnings.simplefilter("always", category=ImportWarning)

                    mujoco = import_mujoco_module()

                    import mujoco_warp
                    from mujoco_warp._src.types import ContactType

                    # Inspect every member so a stale ALL mask cannot hide a new flag.
                    overflow_bits = 0
                    for flag in mujoco_warp.OverflowType.__members__.values():
                        overflow_bits |= int(flag)
                    if overflow_bits & ~0xFFFF:
                        raise RuntimeError(
                            "Incompatible mujoco-warp OverflowType: flags exceed reserved bits 0-15 "
                            f"(mask {overflow_bits:#x}). Newton's overflow bit layout must be updated "
                            "before using this backend."
                        )

                    cls._mujoco = mujoco
                    cls._mujoco_warp = mujoco_warp
                    cls._constraint_contact_type = int(ContactType.CONSTRAINT)
            except ImportError as e:
                raise ImportError(
                    "MuJoCo backend not installed. Please refer to https://github.com/google-deepmind/mujoco_warp for installation instructions."
                ) from e
        if not cls._versions_checked:
            try:
                _warn_if_mujoco_versions_mismatch(cls._mujoco, cls._mujoco_warp)
            except Exception:
                pass
            cls._versions_checked = True
        return cls._mujoco, cls._mujoco_warp

    def _set_mujoco_warp_module_options(self) -> None:
        """Reset inherited Warp modes while preserving backend-owned record bounds."""
        for module in _mujoco_warp_deterministic_modules():
            self._set_module_options({"deterministic": wp.DeterministicMode.NOT_GUARANTEED}, module=module)
        # Native factories select deterministic reductions through model flags.
        # Newton contact conversion is separate and retains the requested mode.
        for module in (kernels, convert_newton_contacts_to_mjwarp_kernel.module):
            self._set_module_options(
                {"deterministic": self._deterministic, "deterministic_max_records": 0}, module=module
            )

    @staticmethod
    def _parse_integrator(value: str | int, context: dict[str, Any] | None = None) -> int:
        """Parse integrator option: Euler=0, RK4=1, implicit=2, implicitfast=3, discrete=4."""
        return SolverMuJoCo._parse_named_int(
            value, {"euler": 0, "rk4": 1, "implicit": 2, "implicitfast": 3, "discrete": 4}
        )

    @staticmethod
    def _parse_solver(value: str | int, context: dict[str, Any] | None = None) -> int:
        """Parse solver option: CG=1, Newton=2. PGS (0) is not supported."""
        return SolverMuJoCo._parse_named_int(value, {"cg": 1, "newton": 2})

    @staticmethod
    def _parse_cone(value: str | int, context: dict[str, Any] | None = None) -> int:
        """Parse cone option: pyramidal=0, elliptic=1."""
        return SolverMuJoCo._parse_named_int(value, {"pyramidal": 0, "elliptic": 1})

    @staticmethod
    def _parse_jacobian(value: str | int, context: dict[str, Any] | None = None) -> int:
        """Parse jacobian option: dense=0, sparse=1, auto=2."""
        return SolverMuJoCo._parse_named_int(value, {"dense": 0, "sparse": 1, "auto": 2})

    @staticmethod
    def _parse_sleep_policy(value: str | int, context: dict[str, Any] | None = None) -> int:
        """Parse body sleep policy: auto=0, never=3, allowed=4, init=5."""
        return SolverMuJoCo._parse_named_int(
            value,
            {
                "auto": SolverMuJoCo.SleepPolicy.AUTO,
                "never": SolverMuJoCo.SleepPolicy.NEVER,
                "allowed": SolverMuJoCo.SleepPolicy.ALLOWED,
                "init": SolverMuJoCo.SleepPolicy.INIT,
            },
        )

    @staticmethod
    def _warn_unsupported_usd_collision_mask(value: Any, context: dict[str, Any]) -> None:
        """Warn that a USD collision mask is ignored and leave the shape's mask unset."""
        warnings.warn(
            f"Ignoring '{context['attr'].usd_attribute_name}' on {context['prim'].GetPath()}: the MjcPhysics "
            "schema does not define it, and Newton does not read MuJoCo collision masks from USD. Express "
            "collision filtering with newton:selfCollisionEnabled, PhysicsFilteredPairsAPI, or "
            "PhysicsCollisionGroup.",
            NewtonWarning,
            stacklevel=_external_warning_stacklevel(),
        )
        return None

    @staticmethod
    def _parse_enable_disable(value: str | bool | int, context: dict[str, Any] | None = None) -> bool:
        """Parse MuJoCo enable/disable values."""
        if isinstance(value, bool | np.bool_):
            return bool(value)
        if isinstance(value, int | np.integer):
            return bool(value)
        parsed = str(value).lower().strip()
        if parsed in ("enable", "true", "1"):
            return True
        if parsed in ("disable", "false", "0"):
            return False
        raise ValueError(f"Expected enable or disable, got {value!r}.")

    @staticmethod
    def _parse_named_int(value: str | int, mapping: dict[str, int]) -> int:
        """Parse string-valued enums to int, otherwise return int(value)."""
        if isinstance(value, int | np.integer):
            return int(value)
        lower_value = str(value).lower().strip()
        if lower_value in mapping:
            return mapping[lower_value]
        # Support MuJoCo enum string reprs like "mjtCone.mjCONE_ELLIPTIC".
        last_component = lower_value.rsplit(".", maxsplit=1)[-1]
        if last_component in mapping:
            return mapping[last_component]
        enum_suffix = last_component.rsplit("_", maxsplit=1)[-1]
        if enum_suffix in mapping:
            return mapping[enum_suffix]
        return int(lower_value)

    @staticmethod
    def _solref_value_transformer(value: str, context: dict[str, Any] | None = None) -> wp.vec2:
        """Parse an MJCF solref-type value with MuJoCo's shorthand semantics.

        MuJoCo keeps its default ``(0.02, 1.0)`` for missing trailing components, so
        ``solreflimit="0.005"`` means ``(0.005, 1.0)``; ``MjSpec.to_xml()`` writes this form.
        The generic custom-attribute parser pads from the attribute's registered default
        instead, which for ``mujoco:solref`` and ``mujoco:solreflimit`` is the ``(0, 0)``
        "not authored" sentinel: the shorthand would become dampratio 0.

        ``parse_vec`` in ``import_mjcf.py`` applies the same rule to ``_SOLREF_SHORTHAND_KEYS``;
        keep the two in step.
        """
        parts = [float(x) for x in str(value).split()]
        if not 1 <= len(parts) <= 2:
            raise ValueError(f"Expected 1 or 2 solref values, got {value!r}.")
        return wp.vec2(*parts, *DEFAULT_LIMIT_SOLREF[len(parts) :])

    @staticmethod
    def _angle_value_transformer(value: str, context: dict[str, Any] | None) -> float:
        """Transform angle values from MJCF, converting deg to rad for angular joints.

        For attributes like springref and ref that represent angles,
        parses the string value and multiplies by pi/180 when use_degrees=True and joint is angular.
        """
        parsed = string_to_warp(value, wp.float32, 0.0)
        if context is not None:
            joint_type = context.get("joint_type")
            use_degrees = context.get("use_degrees", False)
            is_angular = joint_type in ["hinge", "ball"]
            if is_angular and use_degrees:
                return parsed * (np.pi / 180)
        return parsed

    @staticmethod
    def _is_mjc_actuator_prim(prim: Any, _context: dict[str, Any]) -> bool:
        """Filter for prims of type ``MjcActuator`` for USD parsing.

        This is used as the ``usd_prim_filter`` for the ``mujoco:actuator`` custom frequency.
        Returns True for USD Prim objects whose type name is ``MjcActuator``.

        Args:
            prim: The USD prim to check.
            _context: Context dictionary with parsing results (path maps, units, etc.).
                This matches the return value of :meth:`newton.ModelBuilder.add_usd`.

        Returns:
            True if the prim is an MjcActuator, False otherwise.
        """
        return prim.GetTypeName() == "MjcActuator"

    @staticmethod
    def _is_mjc_tendon_prim(prim: Any, _context: dict[str, Any]) -> bool:
        """Filter for prims of type ``MjcTendon`` for USD parsing.

        This is used as the ``usd_prim_filter`` for the ``mujoco:tendon`` custom frequency.
        Returns True for USD Prim objects whose type name is ``MjcTendon``.

        Args:
            prim: The USD prim to check.
            _context: Context dictionary with parsing results (path maps, units, etc.).
                This matches the return value of :meth:`newton.ModelBuilder.add_usd`.

        Returns:
            True if the prim is an MjcTendon, False otherwise.
        """
        return prim.GetTypeName() == "MjcTendon"

    @staticmethod
    def _parse_mjc_fixed_tendon_joint_entries(prim, builder: ModelBuilder) -> list[tuple[int, float]]:
        """Parse fixed tendon joint/coefficient entries from an MjcTendon prim.

        Returns:
            List of ``(joint_index, coef)`` entries in authored tendon path order.
        """
        tendon_type_attr = prim.GetAttribute("mjc:type")
        tendon_type = tendon_type_attr.Get() if tendon_type_attr else None
        if tendon_type is None or str(tendon_type).lower() != "fixed":
            return []

        path_rel = prim.GetRelationship("mjc:path")
        path_targets = list(path_rel.GetTargets()) if path_rel else []
        if len(path_targets) == 0:
            return []

        indices_attr = prim.GetAttribute("mjc:path:indices")
        authored_indices = indices_attr.Get() if indices_attr else None
        indices = list(authored_indices) if authored_indices is not None and len(authored_indices) > 0 else None
        if indices is None:
            # If indices are omitted, keep authored relationship order.
            indices = list(range(len(path_targets)))

        coef_attr = prim.GetAttribute("mjc:path:coef")
        authored_coef = coef_attr.Get() if coef_attr else None
        coefs = list(authored_coef) if authored_coef is not None else []

        joint_entries: list[tuple[int, float]] = []
        for i, path_idx in enumerate(indices):
            path_idx_int = int(path_idx)
            if path_idx_int < 0 or path_idx_int >= len(path_targets):
                warnings.warn(
                    f"MjcTendon {prim.GetPath()} has out-of-range mjc:path:indices entry {path_idx_int}. Skipping.",
                    NewtonWarning,
                    stacklevel=2,
                )
                continue

            joint_path = str(path_targets[path_idx_int])
            try:
                joint_idx = builder.joint_label.index(joint_path)
            except ValueError:
                warnings.warn(
                    f"MjcTendon {prim.GetPath()} references unknown joint path {joint_path}. Skipping.",
                    NewtonWarning,
                    stacklevel=2,
                )
                continue

            coef = float(coefs[i]) if i < len(coefs) else 1.0
            joint_entries.append((joint_idx, coef))

        return joint_entries

    @staticmethod
    def _expand_mjc_tendon_joint_rows(prim, context: dict[str, Any]) -> Iterable[dict[str, Any]]:
        """Expand one MjcTendon prim into 0..N mujoco:tendon_joint rows."""
        builder = context.get("builder")
        if not isinstance(builder, ModelBuilder):
            return []

        joint_entries = SolverMuJoCo._parse_mjc_fixed_tendon_joint_entries(prim, builder)
        return [
            {
                "mujoco:tendon_joint": joint_idx,
                "mujoco:tendon_joint_dof": -1,
                "mujoco:tendon_coef": coef,
            }
            for joint_idx, coef in joint_entries
        ]

    @staticmethod
    def _mjc_tendon_type(prim) -> int:
        """Resolve the USD tendon type, including the schema's spatial default."""
        attr = prim.GetAttribute("mjc:type")
        value = attr.Get() if attr else None
        return {"fixed": 0, "spatial": 1}.get(str(value).lower() if value is not None else "spatial", -1)

    @staticmethod
    def _parse_mjc_spatial_tendon_wrap_rows(prim, context: dict[str, Any]) -> list[dict[str, Any]]:
        """Decode a spatial path into wrap rows, rejecting invalid paths as a whole.

        Path indices may repeat relationship targets. Segments and side-site indices
        address this expanded path, while divisors are indexed by segment number.
        """
        if SolverMuJoCo._mjc_tendon_type(prim) != 1:
            return []

        def read_array(name: str) -> list:
            attr = prim.GetAttribute(name)
            value = attr.Get() if attr else None
            return list(value) if value is not None else []

        path_rel = prim.GetRelationship("mjc:path")
        targets = list(path_rel.GetTargets()) if path_rel else []
        indices = read_array("mjc:path:indices") or list(range(len(targets)))
        segments = read_array("mjc:path:segments")
        divisors = read_array("mjc:path:divisors")
        side_rel = prim.GetRelationship("mjc:sideSites")
        side_targets = list(side_rel.GetTargets()) if side_rel else []
        side_indices = read_array("mjc:sideSites:indices")

        if not indices:
            raise ValueError("mjc:path has no wrap targets")
        if segments and len(segments) != len(indices):
            raise ValueError("mjc:path:segments must have one entry per path index")
        if side_indices and len(side_indices) != len(indices):
            raise ValueError("mjc:sideSites:indices must have one entry per path index")

        builder = context["builder"]
        shape_map = context["result"]["path_shape_map"]
        rows = []
        last_segment = 0
        for i, path_index in enumerate(indices):
            if path_index < 0 or path_index >= len(targets):
                raise ValueError(f"mjc:path:indices entry {path_index} is out of range")

            if segments:
                segment = segments[i]
                if segment < last_segment:
                    raise ValueError("mjc:path:segments must be non-negative and non-decreasing")
                if segment >= len(divisors):
                    raise ValueError(f"mjc:path:divisors has no entry for segment {segment}")
                divisor = float(divisors[segment])
                if not math.isfinite(divisor) or divisor <= 0.0:
                    raise ValueError(f"mjc:path:divisors entry for segment {segment} must be finite and positive")
                if segment > last_segment or (i == 0 and divisor != 1.0):
                    rows.append({"mujoco:tendon_wrap_type": 2, "mujoco:tendon_wrap_prm": divisor})
                last_segment = segment

            shape_path = str(targets[path_index])
            shape_index = shape_map.get(shape_path)
            if shape_index is None:
                raise ValueError(f"wrap target {shape_path} is not an imported shape")
            is_site = bool(builder.shape_flags[shape_index] & ShapeFlags.SITE)
            if not is_site and builder.shape_type[shape_index] not in (GeoType.SPHERE, GeoType.CYLINDER):
                raise ValueError(f"wrap geometry {shape_path} must be a sphere or cylinder")

            side_shape = -1
            if side_indices:
                side_index = side_indices[i]
                if side_index < -1 or side_index >= len(side_targets):
                    raise ValueError(f"mjc:sideSites:indices entry {side_index} is out of range")
                if not is_site and side_index >= 0:
                    side_path = str(side_targets[side_index])
                    side_shape = shape_map.get(side_path, -1)
                    if side_shape < 0 or not builder.shape_flags[side_shape] & ShapeFlags.SITE:
                        raise ValueError(f"side site {side_path} is not an imported site")

            rows.append(
                {
                    "mujoco:tendon_wrap_type": 0 if is_site else 1,
                    "mujoco:tendon_wrap_shape": shape_index,
                    "mujoco:tendon_wrap_sidesite": side_shape,
                }
            )
        return rows

    @staticmethod
    def _expand_mjc_tendon_wrap_rows(prim, context: dict[str, Any]) -> Iterable[dict[str, Any]]:
        """Expand one spatial MjcTendon into wrap rows, warning if its path is invalid."""
        try:
            return SolverMuJoCo._parse_mjc_spatial_tendon_wrap_rows(prim, context)
        except ValueError as error:
            warnings.warn(f"Skipping spatial MjcTendon {prim.GetPath()}: {error}.", NewtonWarning, stacklevel=2)
            return []

    @staticmethod
    def _dense_custom_attribute_values(builder: ModelBuilder, key: str) -> list[Any]:
        """Return a default-filled list for one custom-frequency attribute."""
        attribute = builder.custom_attributes[key]
        count = builder._custom_frequency_counts.get(str(attribute.frequency), 0)
        values = attribute.values
        if isinstance(values, dict):
            return [values.get(row, attribute.default) for row in range(count)]
        return [
            values[row] if values is not None and row < len(values) and values[row] is not None else attribute.default
            for row in range(count)
        ]

    @staticmethod
    def _joint_owner(builder: ModelBuilder, joint_idx: int) -> int:
        """Return a joint's articulation, or -1 for an invalid or unowned joint."""
        if 0 <= joint_idx < len(builder.joint_articulation):
            return int(builder.joint_articulation[joint_idx])
        return -1

    @staticmethod
    def _body_owners(builder: ModelBuilder) -> list[int]:
        """Return the unique articulation containing each body."""
        owner_sets = [set() for _ in range(builder.body_count)]
        for joint_idx, child_idx in enumerate(builder.joint_child):
            owner = SolverMuJoCo._joint_owner(builder, joint_idx)
            if owner >= 0 and 0 <= int(child_idx) < len(owner_sets):
                owner_sets[int(child_idx)].add(owner)
        return [next(iter(owners)) if len(owners) == 1 else -1 for owners in owner_sets]

    @staticmethod
    def _shape_owners(builder: ModelBuilder, body_owners: list[int] | None = None) -> list[int]:
        """Return the articulation containing each shape."""
        if body_owners is None:
            body_owners = SolverMuJoCo._body_owners(builder)
        return [body_owners[int(body)] if 0 <= int(body) < len(body_owners) else -1 for body in builder.shape_body]

    @staticmethod
    def _dof_owners(builder: ModelBuilder) -> list[int]:
        """Return the articulation containing each joint degree of freedom."""
        owners = [-1] * builder.joint_dof_count
        for joint_idx, dof_start in enumerate(builder.joint_qd_start):
            linear_count, angular_count = builder.joint_dof_dim[joint_idx]
            dof_end = int(dof_start) + linear_count + angular_count
            for dof_idx in range(int(dof_start), min(dof_end, len(owners))):
                owners[dof_idx] = SolverMuJoCo._joint_owner(builder, joint_idx)
        return owners

    @staticmethod
    def _resolve_mujoco_tendon_joint_owners(builder: ModelBuilder) -> list[int]:
        """Resolve the articulation owner of every fixed-tendon joint row."""
        return [
            SolverMuJoCo._joint_owner(builder, int(joint_idx))
            for joint_idx in SolverMuJoCo._dense_custom_attribute_values(builder, "mujoco:tendon_joint")
        ]

    @staticmethod
    def _resolve_mujoco_tendon_wrap_owners(builder: ModelBuilder) -> list[int]:
        """Resolve the articulation owner of every spatial-tendon wrap row."""
        shape_owners = SolverMuJoCo._shape_owners(builder)
        wrap_shapes = SolverMuJoCo._dense_custom_attribute_values(builder, "mujoco:tendon_wrap_shape")
        wrap_owners = [
            shape_owners[int(shape_idx)] if 0 <= int(shape_idx) < len(shape_owners) else -1 for shape_idx in wrap_shapes
        ]
        wrap_addresses = SolverMuJoCo._dense_custom_attribute_values(builder, "mujoco:tendon_wrap_adr")
        wrap_counts = SolverMuJoCo._dense_custom_attribute_values(builder, "mujoco:tendon_wrap_num")

        for wrap_address, wrap_count in zip(wrap_addresses, wrap_counts, strict=True):
            start = int(wrap_address)
            end = start + int(wrap_count)
            if start < 0 or end > len(wrap_owners):
                continue
            owners = {owner for owner in wrap_owners[start:end] if owner >= 0}
            if len(owners) == 1:
                owner = owners.pop()
                for wrap_idx in range(start, end):
                    if wrap_owners[wrap_idx] < 0 and int(wrap_shapes[wrap_idx]) < 0:
                        wrap_owners[wrap_idx] = owner
        return wrap_owners

    @staticmethod
    def _resolve_mujoco_tendon_owners(builder: ModelBuilder) -> list[int]:
        """Resolve the articulation owner of every tendon row."""
        joint_owners = SolverMuJoCo._resolve_mujoco_tendon_joint_owners(builder)
        wrap_owners = SolverMuJoCo._resolve_mujoco_tendon_wrap_owners(builder)
        joint_addresses = SolverMuJoCo._dense_custom_attribute_values(builder, "mujoco:tendon_joint_adr")
        joint_counts = SolverMuJoCo._dense_custom_attribute_values(builder, "mujoco:tendon_joint_num")
        wrap_addresses = SolverMuJoCo._dense_custom_attribute_values(builder, "mujoco:tendon_wrap_adr")
        wrap_counts = SolverMuJoCo._dense_custom_attribute_values(builder, "mujoco:tendon_wrap_num")

        tendon_owners = []
        for joint_address, joint_count, wrap_address, wrap_count in zip(
            joint_addresses, joint_counts, wrap_addresses, wrap_counts, strict=True
        ):
            joint_start = int(joint_address)
            joint_count_int = int(joint_count)
            joint_end = joint_start + joint_count_int
            wrap_start = int(wrap_address)
            wrap_count_int = int(wrap_count)
            wrap_end = wrap_start + wrap_count_int
            if (
                joint_start < 0
                or joint_count_int < 0
                or joint_end > len(joint_owners)
                or wrap_start < 0
                or wrap_count_int < 0
                or wrap_end > len(wrap_owners)
            ):
                tendon_owners.append(-1)
                continue

            owners = {owner for owner in joint_owners[joint_start:joint_end] if owner >= 0}
            owners.update(owner for owner in wrap_owners[wrap_start:wrap_end] if owner >= 0)
            tendon_owners.append(owners.pop() if len(owners) == 1 else -1)
        return tendon_owners

    @staticmethod
    def _resolve_mujoco_actuator_owners(builder: ModelBuilder) -> list[int]:
        """Resolve actuator owners from their transmission targets."""
        tendon_owners = SolverMuJoCo._resolve_mujoco_tendon_owners(builder)
        tendon_labels = SolverMuJoCo._dense_custom_attribute_values(builder, "mujoco:tendon_label")
        transmissions = SolverMuJoCo._dense_custom_attribute_values(builder, "mujoco:actuator_trnid")
        transmission_types = SolverMuJoCo._dense_custom_attribute_values(builder, "mujoco:actuator_trntype")
        target_labels = SolverMuJoCo._dense_custom_attribute_values(builder, "mujoco:actuator_target_label")
        joint_owners = [SolverMuJoCo._joint_owner(builder, joint_idx) for joint_idx in range(builder.joint_count)]
        dof_owners = SolverMuJoCo._dof_owners(builder)
        body_owners = SolverMuJoCo._body_owners(builder)
        shape_owners = SolverMuJoCo._shape_owners(builder, body_owners)

        dof_label_attribute = builder.custom_attributes.get("mujoco:joint_dof_label")
        dof_labels: list[str] = []
        if dof_label_attribute is not None:
            values = dof_label_attribute.values
            dof_labels = [
                str(values.get(row, dof_label_attribute.default))
                if isinstance(values, dict)
                else str(
                    values[row]
                    if values is not None and row < len(values) and values[row] is not None
                    else dof_label_attribute.default
                )
                for row in range(builder.joint_dof_count)
            ]

        label_owner_sources = []
        for labels, label_owners in (
            (dof_labels, dof_owners),
            (builder.joint_label, joint_owners),
            (tendon_labels, tendon_owners),
            (builder.shape_label, shape_owners),
            (builder.body_label, body_owners),
        ):
            label_indices = {}
            for label_idx, label in enumerate(labels):
                label_indices.setdefault(label, label_idx)
            label_owner_sources.append((label_indices, label_owners))

        owners = []
        for transmission, raw_transmission_type, raw_target_label in zip(
            transmissions, transmission_types, target_labels, strict=True
        ):
            target_idx = int(transmission[0])
            target_idx_alt = int(transmission[1])
            transmission_type = int(raw_transmission_type)
            target_label = str(raw_target_label)

            owner = -1
            if target_label:
                # USD actuator rows may be visited before their target and retain a
                # provisional transmission type. The scene path is authoritative.
                for label_indices, label_owners in label_owner_sources:
                    label_idx = label_indices.get(target_label)
                    if label_idx is None:
                        continue
                    owner = label_owners[label_idx] if label_idx < len(label_owners) else -1
                    break

            if owner < 0:
                if transmission_type in (
                    int(SolverMuJoCo.TrnType.JOINT),
                    int(SolverMuJoCo.TrnType.JOINT_IN_PARENT),
                ):
                    owner = dof_owners[target_idx] if 0 <= target_idx < len(dof_owners) else -1
                elif transmission_type == int(SolverMuJoCo.TrnType.TENDON):
                    owner = tendon_owners[target_idx] if 0 <= target_idx < len(tendon_owners) else -1
                elif transmission_type == int(SolverMuJoCo.TrnType.BODY):
                    owner = body_owners[target_idx] if 0 <= target_idx < len(body_owners) else -1
                elif transmission_type == int(SolverMuJoCo.TrnType.SITE):
                    # USD site rows use zero as a sentinel and must resolve by label.
                    if not target_label:
                        owner = shape_owners[target_idx] if 0 <= target_idx < len(shape_owners) else -1
                elif transmission_type == int(SolverMuJoCo.TrnType.SLIDERCRANK):
                    slider_owners = {
                        shape_owners[shape_idx]
                        for shape_idx in (target_idx, target_idx_alt)
                        if 0 <= shape_idx < len(shape_owners) and shape_owners[shape_idx] >= 0
                    }
                    owner = slider_owners.pop() if len(slider_owners) == 1 else -1
            owners.append(owner)
        return owners

    @override
    @classmethod
    def register_custom_attributes(cls, builder: ModelBuilder) -> None:
        """
        Declare custom attributes to be allocated on the Model object within the ``mujoco`` namespace.
        Legacy ``dof_passive_stiffness`` and ``dof_springref`` inputs are converted once into
        ``Model.joint_stiffness`` and ``Model.joint_rest_q`` during finalization.
        Runtime ``dof_passive_stiffness`` remains a deprecated alias to the core stiffness
        array. Runtime ``dof_springref`` is a deprecated alias to ``Model.joint_rest_q`` when
        their layouts and values coincide and does not exist otherwise; see
        :ref:`mujoco-joint-spring-migration`.
        ``dof_springdamper`` holds construction-time pairs (time constant [s], damping ratio).
        Solver construction resolves positive pairs into ``Model.joint_stiffness`` and
        ``Model.joint_damping`` and clears the consumed pairs to zero. Positive pairs on
        joints without MuJoCo DOFs raise ``ValueError``. Notifications do not read this
        input. Use the core gains for runtime edits, or assign new pairs before
        constructing another solver to resolve them again.
        Custom attributes use ``CustomAttribute.usd_attribute_name`` with the ``mjc:`` prefix (e.g. ``"mjc:condim"``)
        to leverage the MuJoCo USD schema where attributes are named ``"mjc:attr"`` rather than ``"newton:mujoco:attr"``.
        """
        # Register custom frequencies before adding attributes that use them
        # This is required as custom frequencies must be registered before use

        # Note: only attributes with usd_attribute_name defined are parsed from USD at the moment.

        _register_equality_constraint_attributes(builder)
        flex._register_flex_attributes(builder)

        def parse_solreflimit_mode_usd(_value: Any, context: dict[str, Any]) -> int | None:
            prim = context.get("prim")
            if prim is None:
                return None
            solreflimit_attr = prim.GetAttribute("mjc:solreflimit")
            if solreflimit_attr is not None and solreflimit_attr.HasAuthoredValue():
                return SOLREF_MODE_RAW
            return None

        def parse_solref_mode_usd(_value: Any, context: dict[str, Any]) -> int | None:
            prim = context.get("prim")
            if prim is None:
                return None
            solref_attr = prim.GetAttribute("mjc:solref")
            has_solref = bool(solref_attr and solref_attr.HasAuthoredValue())
            mode_attr = prim.GetAttribute("newton:mujoco:solref_mode")
            if not mode_attr or not mode_attr.HasAuthoredValue():
                return SOLREF_MODE_RAW if has_solref else SOLREF_MODE_MJCF_DEFAULT

            mode = mode_attr.Get()
            if mode_attr.GetTypeName() != "int" or mode not in (
                SOLREF_MODE_FORCE_SPACE,
                SOLREF_MODE_RAW,
                SOLREF_MODE_MJCF_DEFAULT,
            ):
                raise ValueError(
                    f"{mode_attr.GetPath()} must be an int selecting force-space (0), raw (1), "
                    f"or MJCF default (2), got {mode!r} ({mode_attr.GetTypeName()})."
                )
            if mode == SOLREF_MODE_RAW and not has_solref:
                raise ValueError(f"{mode_attr.GetPath()} selects raw mode (1), which requires an authored mjc:solref.")
            return mode

        def parse_joint_angle_usd(value: Any, context: dict[str, Any]) -> float:
            """Convert a revolute MuJoCo joint coordinate to radians.

            ``mjc:ref`` and ``mjc:springref`` use the units declared by ``mjc:compiler:angle``; the mjcPhysics
            schema defaults an unauthored value to degrees.
            """
            from ...usd.schemas import _mjc_angle_scale  # noqa: PLC0415

            angle = float(value)
            prim = context.get("prim")
            if prim is None or prim.GetTypeName() != "PhysicsRevoluteJoint":
                return angle
            return angle * _mjc_angle_scale(context.get("physics_scene_prim"))

        # region custom frequencies
        builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="pair", namespace="mujoco"))
        builder.add_custom_frequency(
            ModelBuilder.CustomFrequency(
                name="actuator",
                namespace="mujoco",
                usd_prim_filter=cls._is_mjc_actuator_prim,
                articulation_owner_attribute="mujoco:actuator_articulation",
                articulation_owner_resolver=cls._resolve_mujoco_actuator_owners,
                label_attribute="mujoco:actuator_label",
            )
        )
        builder.add_custom_frequency(
            ModelBuilder.CustomFrequency(
                name="tendon",
                namespace="mujoco",
                usd_prim_filter=cls._is_mjc_tendon_prim,
                articulation_owner_attribute="mujoco:tendon_articulation",
                articulation_owner_resolver=cls._resolve_mujoco_tendon_owners,
                label_attribute="mujoco:tendon_label",
            )
        )
        builder.add_custom_frequency(
            ModelBuilder.CustomFrequency(
                name="tendon_joint",
                namespace="mujoco",
                usd_prim_filter=cls._is_mjc_tendon_prim,
                usd_entry_expander=cls._expand_mjc_tendon_joint_rows,
                articulation_owner_attribute="mujoco:tendon_joint_articulation",
                articulation_owner_resolver=cls._resolve_mujoco_tendon_joint_owners,
            )
        )
        builder.add_custom_frequency(
            ModelBuilder.CustomFrequency(
                name="tendon_wrap",
                namespace="mujoco",
                usd_prim_filter=cls._is_mjc_tendon_prim,
                usd_entry_expander=cls._expand_mjc_tendon_wrap_rows,
                articulation_owner_attribute="mujoco:tendon_wrap_articulation",
                articulation_owner_resolver=cls._resolve_mujoco_tendon_wrap_owners,
            )
        )
        # endregion custom frequencies

        # region geom attributes
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="contype",
                frequency=AttributeFrequency.SHAPE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int64,
                default=MUJOCO_COLLISION_MASK_UNSET,
                namespace="mujoco",
                # MjcPhysics does not define this name; read it only to warn that it is ignored.
                usd_attribute_name="mjc:contype",
                usd_value_transformer=cls._warn_unsupported_usd_collision_mask,
                mjcf_attribute_name="contype",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="conaffinity",
                frequency=AttributeFrequency.SHAPE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int64,
                default=MUJOCO_COLLISION_MASK_UNSET,
                namespace="mujoco",
                usd_attribute_name="mjc:conaffinity",
                usd_value_transformer=cls._warn_unsupported_usd_collision_mask,
                mjcf_attribute_name="conaffinity",
            )
        )
        # Record the collision group add_mjcf() compiled for each shape, or 0 if
        # none. The merge handler renumbers a negative group only while its
        # shapes still have this value, so groups assigned later are kept.
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="compiled_collision_group",
                frequency=AttributeFrequency.SHAPE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=0,
                namespace="mujoco",
                merge_handler=renumber_merged_collision_groups,
            )
        )
        # Record which add_mjcf() call supplied each shape's masks. This is not
        # another mask: it prevents equal bit numbers from separate files from
        # being treated as if they were authored together. The importer uses
        # the index of the first shape it adds as the domain ID, so declaring
        # a shape reference lets builder merges offset domains like any other
        # shape index and keeps copies from separate builders distinct.
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="collision_mask_domain",
                frequency=AttributeFrequency.SHAPE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int64,
                default=MUJOCO_COLLISION_MASK_DOMAIN_UNSET,
                namespace="mujoco",
                references="shape",
            )
        )
        # Deprecated alias of ShapeConfig.friction_mode. Importers set the friction mode instead; values
        # set in code are folded into it at finalize().
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="condim",
                frequency=AttributeFrequency.SHAPE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=3,
                namespace="mujoco",
                usd_attribute_name="mjc:condim",
                mjcf_value_transformer=skip_imported_condim,
            )
        )
        builder._add_custom_attribute_model_finalizer("mujoco:condim", finalize_condim)
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="geom_group",
                frequency=AttributeFrequency.SHAPE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=0,
                namespace="mujoco",
                usd_attribute_name="mjc:group",
                mjcf_attribute_name="group",
            )
        )
        # MJCF stores this on the hfield asset, not the geom. Keep it per shape
        # so builder copies preserve the authored collision volume.
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="hfield_base",
                frequency=AttributeFrequency.SHAPE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=-1.0,
                namespace="mujoco",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="geom_priority",
                frequency=AttributeFrequency.SHAPE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=0,
                namespace="mujoco",
                usd_attribute_name="mjc:priority",
                mjcf_attribute_name="priority",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="geom_solimp",
                notify_flags=ModelFlags.SHAPE_PROPERTIES,
                frequency=AttributeFrequency.SHAPE,
                assignment=AttributeAssignment.MODEL,
                dtype=vec5,
                default=vec5(0.9, 0.95, 0.001, 0.5, 2.0),
                namespace="mujoco",
                usd_attribute_name="mjc:solimp",
                mjcf_attribute_name="solimp",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="geom_solmix",
                notify_flags=ModelFlags.SHAPE_PROPERTIES,
                frequency=AttributeFrequency.SHAPE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=1.0,
                namespace="mujoco",
                usd_attribute_name="mjc:solmix",
                mjcf_attribute_name="solmix",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="solref",
                notify_flags=ModelFlags.SHAPE_PROPERTIES,
                frequency=AttributeFrequency.SHAPE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.vec2,
                # Sentinel for "not authored". MJCF/USD import fills this only
                # when a raw MuJoCo ``solref`` was explicitly authored.
                default=wp.vec2(0.0, 0.0),
                namespace="mujoco",
                usd_attribute_name="mjc:solref",
                mjcf_attribute_name="solref",
                mjcf_value_transformer=cls._solref_value_transformer,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="solref_mode",
                notify_flags=ModelFlags.SHAPE_PROPERTIES,
                frequency=AttributeFrequency.SHAPE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                # See docs/solvers/mujoco.rst > "Shape-material contact
                # stiffness and damping" for the three modes. Default is
                # MJCF_DEFAULT so existing builder-API ke/kd defaults keep
                # working; opt into force-space scaling by setting
                # model.mujoco.solref_mode[shape] = SOLREF_MODE_FORCE_SPACE.
                default=SOLREF_MODE_MJCF_DEFAULT,
                namespace="mujoco",
                usd_attribute_name="*",
                usd_value_transformer=parse_solref_mode_usd,
            )
        )
        # endregion geom attributes

        # region body and joint attributes
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="limit_margin",
                notify_flags=ModelFlags.JOINT_DOF_FORCE_PROPERTIES,
                frequency=AttributeFrequency.JOINT_DOF,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="mujoco",
                usd_attribute_name="mjc:margin",
                mjcf_attribute_name="margin",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="solimplimit",
                notify_flags=ModelFlags.JOINT_DOF_FORCE_PROPERTIES,
                frequency=AttributeFrequency.JOINT_DOF,
                assignment=AttributeAssignment.MODEL,
                dtype=vec5,
                default=vec5(0.9, 0.95, 0.001, 0.5, 2.0),
                namespace="mujoco",
                usd_attribute_name="mjc:solimplimit",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="solreflimit",
                notify_flags=ModelFlags.JOINT_DOF_FORCE_PROPERTIES,
                frequency=AttributeFrequency.JOINT_DOF,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.vec2,
                # Sentinel for "not authored". MJCF/USD import fills this only
                # when a raw MuJoCo solreflimit was explicitly authored.
                default=wp.vec2(0.0, 0.0),
                namespace="mujoco",
                usd_attribute_name="mjc:solreflimit",
                mjcf_attribute_name="solreflimit",
                mjcf_value_transformer=cls._solref_value_transformer,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="solreflimit_mode",
                notify_flags=ModelFlags.JOINT_DOF_FORCE_PROPERTIES,
                frequency=AttributeFrequency.JOINT_DOF,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                # ``mujoco.solreflimit`` needs out-of-band state because a
                # vec2 value alone cannot distinguish all required cases:
                # SOLREF_MODE_FORCE_SPACE = Newton force-space gains from joint_limit_ke/kd,
                # SOLREF_MODE_RAW = raw MuJoCo solreflimit authored/imported exactly,
                # SOLREF_MODE_MJCF_DEFAULT = implicit MJCF default until gains change.
                # The mode also lets MJCF import preserve authored
                # solreflimit="0 0", which collides with the solreflimit
                # attribute's legacy zero sentinel.
                default=SOLREF_MODE_FORCE_SPACE,
                namespace="mujoco",
                usd_attribute_name="*",
                usd_value_transformer=parse_solreflimit_mode_usd,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="solreflimit_gain_baseline",
                frequency=AttributeFrequency.JOINT_DOF,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.vec2,
                # Importers populate this for provenance-aware first-update
                # detection. A non-finite value means that no import baseline
                # is available; negative infinity remains equality-comparable
                # when builders are merged.
                default=wp.vec2(float("-inf"), float("-inf")),
                namespace="mujoco",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="solreffriction",
                notify_flags=ModelFlags.JOINT_DOF_FORCE_PROPERTIES,
                frequency=AttributeFrequency.JOINT_DOF,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.vec2,
                default=wp.vec2(0.02, 1.0),
                namespace="mujoco",
                usd_attribute_name="mjc:solreffriction",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="solimpfriction",
                notify_flags=ModelFlags.JOINT_DOF_FORCE_PROPERTIES,
                frequency=AttributeFrequency.JOINT_DOF,
                assignment=AttributeAssignment.MODEL,
                dtype=vec5,
                default=vec5(0.9, 0.95, 0.001, 0.5, 2.0),
                namespace="mujoco",
                usd_attribute_name="mjc:solimpfriction",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="gravcomp",
                notify_flags=ModelFlags.BODY_INERTIAL_PROPERTIES,
                frequency=AttributeFrequency.BODY,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="mujoco",
                usd_attribute_name="mjc:gravcomp",
                mjcf_attribute_name="gravcomp",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="sleep_policy",
                frequency=AttributeFrequency.BODY,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=int(cls.SleepPolicy.AUTO),
                namespace="mujoco",
                usd_attribute_name="mjc:sleep",
                mjcf_attribute_name="sleep",
                mjcf_value_transformer=cls._parse_sleep_policy,
                usd_value_transformer=cls._parse_sleep_policy,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="dof_springdamper",
                frequency=AttributeFrequency.JOINT_DOF,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.vec2,
                default=wp.vec2(0.0, 0.0),
                namespace="mujoco",
                usd_attribute_name="mjc:springdamper",
                mjcf_attribute_name="springdamper",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="dof_passive_stiffness",
                frequency=AttributeFrequency.JOINT_DOF,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="mujoco",
                usd_attribute_name="mjc:stiffness",
                mjcf_attribute_name="stiffness",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="dof_springref",
                frequency=AttributeFrequency.JOINT_DOF,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="mujoco",
                usd_attribute_name="mjc:springref",
                mjcf_attribute_name="springref",
                usd_value_transformer=parse_joint_angle_usd,
                mjcf_value_transformer=cls._angle_value_transformer,
            )
        )
        # Accept legacy builder inputs, but keep spring state only in the core model arrays.
        builder._add_custom_attribute_model_finalizer("mujoco:dof_passive_stiffness", finalize_stiffness)
        builder._add_custom_attribute_model_finalizer("mujoco:dof_springref", finalize_springref)
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="dof_ref",
                notify_flags=ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES,
                frequency=AttributeFrequency.JOINT_DOF,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="mujoco",
                usd_attribute_name="mjc:ref",
                mjcf_attribute_name="ref",
                usd_value_transformer=parse_joint_angle_usd,
                mjcf_value_transformer=cls._angle_value_transformer,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="jnt_actgravcomp",
                frequency=AttributeFrequency.JOINT_DOF,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.bool,
                default=False,
                namespace="mujoco",
                usd_attribute_name="mjc:actuatorgravcomp",
                mjcf_attribute_name="actuatorgravcomp",
            )
        )
        # endregion body and joint attributes

        # region solver options
        # Solver options (frequency WORLD for per-world values)
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="impratio",
                frequency=AttributeFrequency.WORLD,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=1.0,
                namespace="mujoco",
                usd_attribute_name="mjc:option:impratio",
                mjcf_attribute_name="impratio",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tolerance",
                frequency=AttributeFrequency.WORLD,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=1e-8,
                namespace="mujoco",
                usd_attribute_name="mjc:option:tolerance",
                mjcf_attribute_name="tolerance",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="ls_tolerance",
                frequency=AttributeFrequency.WORLD,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.01,
                namespace="mujoco",
                usd_attribute_name="mjc:option:ls_tolerance",
                mjcf_attribute_name="ls_tolerance",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="ccd_tolerance",
                frequency=AttributeFrequency.WORLD,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=1e-6,
                namespace="mujoco",
                usd_attribute_name="mjc:option:ccd_tolerance",
                mjcf_attribute_name="ccd_tolerance",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="sleep_tolerance",
                frequency=AttributeFrequency.WORLD,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=1e-3,
                namespace="mujoco",
                usd_attribute_name="mjc:option:sleep_tolerance",
                mjcf_attribute_name="sleep_tolerance",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="enable_sleeping",
                frequency=AttributeFrequency.ONCE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.bool,
                default=False,
                namespace="mujoco",
                mjcf_attribute_name="sleep",
                mjcf_value_transformer=cls._parse_enable_disable,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="density",
                frequency=AttributeFrequency.WORLD,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="mujoco",
                usd_attribute_name="mjc:option:density",
                mjcf_attribute_name="density",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="viscosity",
                frequency=AttributeFrequency.WORLD,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="mujoco",
                usd_attribute_name="mjc:option:viscosity",
                mjcf_attribute_name="viscosity",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="wind",
                frequency=AttributeFrequency.WORLD,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.vec3,
                default=wp.vec3(0.0, 0.0, 0.0),
                namespace="mujoco",
                usd_attribute_name="mjc:option:wind",
                mjcf_attribute_name="wind",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="magnetic",
                frequency=AttributeFrequency.WORLD,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.vec3,
                default=wp.vec3(0.0, -0.5, 0.0),
                namespace="mujoco",
                usd_attribute_name="mjc:option:magnetic",
                mjcf_attribute_name="magnetic",
            )
        )

        # Solver options (frequency ONCE for single value shared across all worlds)
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="iterations",
                frequency=AttributeFrequency.ONCE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=100,
                namespace="mujoco",
                usd_attribute_name="mjc:option:iterations",
                mjcf_attribute_name="iterations",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="ls_iterations",
                frequency=AttributeFrequency.ONCE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=50,
                namespace="mujoco",
                usd_attribute_name="mjc:option:ls_iterations",
                mjcf_attribute_name="ls_iterations",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="noslip_iterations",
                frequency=AttributeFrequency.ONCE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=0,  # MuJoCo default: noslip off
                namespace="mujoco",
                usd_attribute_name="mjc:option:noslip_iterations",
                mjcf_attribute_name="noslip_iterations",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="noslip_tolerance",
                frequency=AttributeFrequency.ONCE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=1e-6,  # MuJoCo default
                namespace="mujoco",
                usd_attribute_name="mjc:option:noslip_tolerance",
                mjcf_attribute_name="noslip_tolerance",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="ccd_iterations",
                frequency=AttributeFrequency.ONCE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=35,  # MuJoCo default
                namespace="mujoco",
                usd_attribute_name="mjc:option:ccd_iterations",
                mjcf_attribute_name="ccd_iterations",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="sdf_iterations",
                frequency=AttributeFrequency.ONCE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=10,
                namespace="mujoco",
                usd_attribute_name="mjc:option:sdf_iterations",
                mjcf_attribute_name="sdf_iterations",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="sdf_initpoints",
                frequency=AttributeFrequency.ONCE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=40,
                namespace="mujoco",
                usd_attribute_name="mjc:option:sdf_initpoints",
                mjcf_attribute_name="sdf_initpoints",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="integrator",
                frequency=AttributeFrequency.ONCE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=3,  # Newton default: implicitfast (not MuJoCo's 0/Euler)
                namespace="mujoco",
                usd_attribute_name="mjc:option:integrator",
                mjcf_attribute_name="integrator",
                mjcf_value_transformer=cls._parse_integrator,
                usd_value_transformer=cls._parse_integrator,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="solver",
                frequency=AttributeFrequency.ONCE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=2,  # Newton
                namespace="mujoco",
                usd_attribute_name="mjc:option:solver",
                mjcf_attribute_name="solver",
                mjcf_value_transformer=cls._parse_solver,
                usd_value_transformer=cls._parse_solver,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="cone",
                frequency=AttributeFrequency.ONCE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=0,  # pyramidal
                namespace="mujoco",
                usd_attribute_name="mjc:option:cone",
                mjcf_attribute_name="cone",
                mjcf_value_transformer=cls._parse_cone,
                usd_value_transformer=cls._parse_cone,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="jacobian",
                frequency=AttributeFrequency.ONCE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=2,  # auto
                namespace="mujoco",
                usd_attribute_name="mjc:option:jacobian",
                mjcf_attribute_name="jacobian",
                mjcf_value_transformer=cls._parse_jacobian,
                usd_value_transformer=cls._parse_jacobian,
            )
        )
        for name, default in cls._FLAG_DEFAULTS.items():
            builder.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name=f"flag_{name}",
                    frequency=AttributeFrequency.ONCE,
                    assignment=AttributeAssignment.MODEL,
                    dtype=wp.bool,
                    default=default,
                    namespace="mujoco",
                    mjcf_attribute_name=name,
                    usd_attribute_name=f"mjc:flag:{name}",
                    mjcf_value_transformer=cls._parse_enable_disable,
                )
            )
        # endregion solver options

        # region pair attributes
        # --- Pair attributes (from MJCF <pair> tag) ---
        # Explicit contact pairs with custom properties. Pairs from the template world and
        # global pairs (world < 0) are used.
        # These are parsed automatically from MJCF <contact><pair> elements.
        # All pair attributes share the "mujoco:pair" custom frequency.
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="pair_world",
                frequency="mujoco:pair",
                dtype=wp.int32,
                default=0,
                namespace="mujoco",
                references="world",
                # No mjcf_attribute_name - this is set automatically during parsing
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="pair_geom1",
                frequency="mujoco:pair",
                dtype=wp.int32,
                default=-1,
                namespace="mujoco",
                references="shape",
                mjcf_attribute_name="geom1",  # Maps to shape index via geom name lookup
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="pair_geom2",
                frequency="mujoco:pair",
                dtype=wp.int32,
                default=-1,
                namespace="mujoco",
                references="shape",
                mjcf_attribute_name="geom2",  # Maps to shape index via geom name lookup
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="pair_condim",
                frequency="mujoco:pair",
                dtype=wp.int32,
                default=3,
                namespace="mujoco",
                mjcf_attribute_name="condim",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="pair_solref",
                notify_flags=ModelFlags.SHAPE_PROPERTIES,
                frequency="mujoco:pair",
                dtype=wp.vec2,
                default=wp.vec2(0.02, 1.0),
                namespace="mujoco",
                mjcf_attribute_name="solref",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="pair_solreffriction",
                notify_flags=ModelFlags.SHAPE_PROPERTIES,
                frequency="mujoco:pair",
                dtype=wp.vec2,
                default=wp.vec2(0.0, 0.0),
                namespace="mujoco",
                mjcf_attribute_name="solreffriction",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="pair_solimp",
                notify_flags=ModelFlags.SHAPE_PROPERTIES,
                frequency="mujoco:pair",
                dtype=vec5,
                default=vec5(0.9, 0.95, 0.001, 0.5, 2.0),
                namespace="mujoco",
                mjcf_attribute_name="solimp",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="pair_margin",
                notify_flags=ModelFlags.SHAPE_PROPERTIES,
                frequency="mujoco:pair",
                dtype=wp.float32,
                default=0.0,
                namespace="mujoco",
                mjcf_attribute_name="margin",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="pair_gap",
                notify_flags=ModelFlags.SHAPE_PROPERTIES,
                frequency="mujoco:pair",
                dtype=wp.float32,
                default=0.0,
                namespace="mujoco",
                mjcf_attribute_name="gap",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="pair_friction",
                notify_flags=ModelFlags.SHAPE_PROPERTIES,
                frequency="mujoco:pair",
                dtype=vec5,
                default=vec5(1.0, 1.0, 0.005, 0.0001, 0.0001),
                namespace="mujoco",
                mjcf_attribute_name="friction",
            )
        )
        # endregion pair attributes

        # region actuator attributes
        # --- MuJoCo General Actuator attributes (mujoco:actuator frequency) ---
        # These are used for general/motor actuators parsed from MJCF
        # All actuator attributes share the "mujoco:actuator" custom frequency.
        # Note: actuator_trnid[0] stores the target index, actuator_trntype determines its meaning (joint/tendon/site)
        def parse_actuator_enum(
            value: Any, mapping: dict[str, int], attribute: str, context: dict[str, Any] | None
        ) -> int:
            """Parse actuator enum values, warning and defaulting to 0 for unrecognized names or ordinals."""
            try:
                # _parse_named_int resolves names, MuJoCo enum reprs and bare ordinals, and raises
                # for anything else. Bare ordinals also need checking against mapping.values(),
                # since _parse_named_int accepts any numeric value or string.
                ordinal = int(SolverMuJoCo._parse_named_int(value, mapping))
                if ordinal in mapping.values():
                    return ordinal
            except ValueError:
                pass
            context = context or {}
            prim = context.get("prim")
            source = f"prim '{prim.GetPath()}'" if prim is not None else f"actuator '{context.get('actuator_name')}'"
            fallback = next(name for name, ordinal in mapping.items() if ordinal == 0)
            logger.warning(
                "Unsupported MuJoCo actuator %s %r on %s; falling back to %r. Supported values are %s.",
                attribute,
                value,
                source,
                fallback,
                sorted(mapping),
            )
            return 0

        actuator_transmission_types = {
            "joint": int(SolverMuJoCo.TrnType.JOINT),
            "jointinparent": int(SolverMuJoCo.TrnType.JOINT_IN_PARENT),
            "tendon": int(SolverMuJoCo.TrnType.TENDON),
            "site": int(SolverMuJoCo.TrnType.SITE),
            "body": int(SolverMuJoCo.TrnType.BODY),
            "slidercrank": int(SolverMuJoCo.TrnType.SLIDERCRANK),
        }
        actuator_dynamics_types = {
            "none": _ActuatorDynamicsType.NONE,
            "integrator": _ActuatorDynamicsType.INTEGRATOR,
            "filter": _ActuatorDynamicsType.FILTER,
            "filterexact": _ActuatorDynamicsType.FILTER_EXACT,
            "muscle": _ActuatorDynamicsType.MUSCLE,
            "dcmotor": _ActuatorDynamicsType.DCMOTOR,
            "user": _ActuatorDynamicsType.USER,
        }
        actuator_gain_types = {
            "fixed": _ActuatorGainType.FIXED,
            "affine": _ActuatorGainType.AFFINE,
            "muscle": _ActuatorGainType.MUSCLE,
            "dcmotor": _ActuatorGainType.DCMOTOR,
            "user": _ActuatorGainType.USER,
        }
        actuator_bias_types = {
            "none": _ActuatorBiasType.NONE,
            "affine": _ActuatorBiasType.AFFINE,
            "muscle": _ActuatorBiasType.MUSCLE,
            "dcmotor": _ActuatorBiasType.DCMOTOR,
            "user": _ActuatorBiasType.USER,
        }

        def parse_trntype(s: str, context: dict[str, Any] | None = None) -> int:
            return parse_actuator_enum(s, actuator_transmission_types, "trntype", context)

        def parse_dyntype(s: str, context: dict[str, Any] | None = None) -> int:
            return parse_actuator_enum(s, actuator_dynamics_types, "dyntype", context)

        def parse_gaintype(s: str, context: dict[str, Any] | None = None) -> int:
            return parse_actuator_enum(s, actuator_gain_types, "gaintype", context)

        def parse_biastype(s: str, context: dict[str, Any] | None = None) -> int:
            return parse_actuator_enum(s, actuator_bias_types, "biastype", context)

        def parse_actuator_damping(s: str, _context: dict[str, Any] | None = None) -> float:
            return float(string_to_warp(s, wp.vec3, wp.vec3(0.0))[0])

        def parse_actuator_dampingpoly(s: str, _context: dict[str, Any] | None = None) -> wp.vec2:
            coefficients = string_to_warp(s, wp.vec3, wp.vec3(0.0))
            return wp.vec2(coefficients[1], coefficients[2])

        def parse_bool(value: Any, context: dict[str, Any] | None = None) -> bool:
            """Parse MJCF/USD boolean values to bool."""
            if isinstance(value, bool):
                return value
            if isinstance(value, int | np.integer):
                return bool(value)
            s = str(value).strip().lower()
            if s == "auto":
                if context is not None:
                    prim = context.get("prim")
                    attr = context.get("attr")
                    if prim is not None and attr is not None:
                        raise NotImplementedError(
                            f"Error while parsing value '{attr.usd_attribute_name}' at prim '{prim.GetPath()}'. Auto boolean values are not supported at the moment."
                        )
                raise NotImplementedError("Auto boolean values are not supported at the moment.")
            return s in ("true", "1")

        def get_usd_range_if_authored(prim, range_attr_name: str) -> tuple[float, float] | None:
            """Return (min, max) for an authored USD range or None if no bounds are authored."""
            min_attr = prim.GetAttribute(f"{range_attr_name}:min")
            max_attr = prim.GetAttribute(f"{range_attr_name}:max")
            min_authored = bool(min_attr and min_attr.HasAuthoredValue())
            max_authored = bool(max_attr and max_attr.HasAuthoredValue())
            if not min_authored and not max_authored:
                return None

            rmin = min_attr.Get() if min_attr else None
            rmax = max_attr.Get() if max_attr else None
            # Some USD assets omit one bound and rely on schema defaults (often 0).
            # Mirror that behavior to avoid falling back to unrelated parser defaults.
            if rmin is None:
                rmin = 0.0
            if rmax is None:
                rmax = 0.0
            return float(rmin), float(rmax)

        def make_usd_range_transformer(range_attr_name: str):
            """Create a transformer that parses a USD min/max range pair."""

            def transform(_: Any, context: dict[str, Any]) -> wp.vec2 | None:
                range_vals = get_usd_range_if_authored(context["prim"], range_attr_name)
                if range_vals is None:
                    return None
                return wp.vec2(range_vals[0], range_vals[1])

            return transform

        def make_usd_has_range_transformer(range_attr_name: str):
            """Create a transformer that returns 1 when a USD range is authored."""

            def transform(_: Any, context: dict[str, Any]) -> int:
                range_vals = get_usd_range_if_authored(context["prim"], range_attr_name)
                return int(range_vals is not None)

            return transform

        def make_usd_limited_transformer(limited_attr_name: str, range_attr_name: str):
            """Create a transformer for MuJoCo tri-state limited tokens.

            The corresponding USD attributes are token-valued with allowed values
            ``"false"``, ``"true"``, and ``"auto"``. We preserve this tristate
            representation as integers ``0/1/2`` and defer any autolimits-based
            resolution to MuJoCo compilation.
            """

            def transform(_: Any, context: dict[str, Any]) -> int:
                prim = context["prim"]

                limited_attr = prim.GetAttribute(limited_attr_name)
                if limited_attr and limited_attr.HasAuthoredValue():
                    return parse_tristate(limited_attr.Get())
                # Keep MuJoCo's default tri-state semantics: omitted means "auto" (2).
                return 2

            return transform

        def _resolve_inheritrange_as_ctrlrange(prim, context: dict[str, Any]) -> tuple[float, float] | None:
            """Resolve mjc:inheritRange to a concrete (lower, upper) control range.

            Reads the target joint's limits from the builder and computes the
            control range Returns None if inheritRange is not authored, zero, or the target joint cannot be found.
            """
            inherit_attr = prim.GetAttribute("mjc:inheritRange")
            if not inherit_attr or not inherit_attr.HasAuthoredValue():
                return None
            inheritrange = float(inherit_attr.Get())
            if inheritrange <= 0:
                return None
            result = context.get("result")
            b = context.get("builder")
            if not result or not b:
                return None
            try:
                target_path = resolve_actuator_target_path(prim)
            except ValueError:
                return None
            path_joint_map = result.get("path_joint_map", {})
            joint_idx = path_joint_map.get(target_path, -1)
            if joint_idx < 0 or joint_idx >= len(b.joint_qd_start):
                return None
            dof_idx = b.joint_qd_start[joint_idx]
            if dof_idx < 0 or dof_idx >= len(b.joint_limit_lower):
                return None
            # Newton limits are relative to the authored pose, while
            # ``actuator_ctrlrange`` is native MuJoCo data in absolute qpos.
            dof_ref_value = 0.0
            ref_attr = b.custom_attributes.get("mujoco:dof_ref")
            if ref_attr is not None and isinstance(ref_attr.values, dict):
                dof_ref_value = float(ref_attr.values.get(dof_idx, ref_attr.default))
            lower = b.joint_limit_lower[dof_idx] + dof_ref_value
            upper = b.joint_limit_upper[dof_idx] + dof_ref_value
            if lower >= upper:
                return None
            mean = (upper + lower) / 2.0
            radius = (upper - lower) / 2.0 * inheritrange
            return (mean - radius, mean + radius)

        def transform_ctrlrange(_: Any, context: dict[str, Any]) -> wp.vec2 | None:
            """Parse mjc:ctrlRange, falling back to inheritrange-derived range."""
            prim = context["prim"]
            range_vals = get_usd_range_if_authored(prim, "mjc:ctrlRange")
            if range_vals is not None:
                return wp.vec2(range_vals[0], range_vals[1])
            resolved = _resolve_inheritrange_as_ctrlrange(prim, context)
            if resolved is not None:
                return wp.vec2(float(resolved[0]), float(resolved[1]))
            return None

        def transform_has_ctrlrange(_: Any, context: dict[str, Any]) -> int:
            """Return 1 when ctrlRange is authored or inheritrange resolves a range."""
            prim = context["prim"]
            if get_usd_range_if_authored(prim, "mjc:ctrlRange") is not None:
                return 1
            if _resolve_inheritrange_as_ctrlrange(prim, context) is not None:
                return 1
            return 0

        def transform_ctrllimited(_: Any, context: dict[str, Any]) -> int:
            """Parse mjc:ctrlLimited, defaulting to true when inheritrange resolves."""
            prim = context["prim"]
            limited_attr = prim.GetAttribute("mjc:ctrlLimited")
            if limited_attr and limited_attr.HasAuthoredValue():
                return parse_tristate(limited_attr.Get())
            if _resolve_inheritrange_as_ctrlrange(prim, context) is not None:
                return 1
            return 2

        def resolve_prim_name(_: str, context: dict[str, Any]) -> str:
            """Return the USD prim path as the attribute value.

            Used as a ``usd_value_transformer`` for custom attributes whose value
            should simply be the scene path of the prim they are defined on (e.g.
            tendon labels).

            Args:
                _: The attribute name (unused).
                context: A dictionary containing at least a ``"prim"`` key with the
                    USD prim being processed.

            Returns:
                The ``Sdf.Path`` of the prim.
            """
            return str(context["prim"].GetPath())

        def resolve_actuator_target_path(prim) -> str:
            """Resolve the single target path referenced by an ``MjcActuator`` prim."""
            rel = prim.GetRelationship("mjc:target")
            target_paths = rel.GetTargets() if rel else []
            if len(target_paths) == 0:
                raise ValueError(f"MjcActuator {prim.GetPath()} is missing a 'mjc:target' relationship")
            if len(target_paths) != 1:
                raise ValueError(f"MjcActuator {prim.GetPath()} has unsupported number of targets: {len(target_paths)}")
            return str(target_paths[0])

        def get_registered_string_values(attribute_name: str) -> list[str]:
            """Return registered string values for a custom attribute."""
            attr = builder.custom_attributes.get(attribute_name)
            if attr is None or attr.values is None:
                return []
            if isinstance(attr.values, dict):
                return [str(attr.values[idx]) for idx in sorted(attr.values.keys())]
            if isinstance(attr.values, list):
                return [str(value) for value in attr.values]
            return []

        def resolve_actuator_target(
            prim,
        ) -> tuple[int, int, str]:
            """Resolve actuator target to (trntype, target_index, target_path).

            Returns (-1, -1, target_path) when the target path cannot be mapped yet.
            This can happen during USD parsing when tendon rows are authored later in
            prim traversal order.
            """
            target_path = resolve_actuator_target_path(prim)
            joint_dof_names = get_registered_string_values("mujoco:joint_dof_label")
            try:
                return int(SolverMuJoCo.TrnType.JOINT), joint_dof_names.index(target_path), target_path
            except ValueError:
                pass

            tendon_names = get_registered_string_values("mujoco:tendon_label")
            try:
                return int(SolverMuJoCo.TrnType.TENDON), tendon_names.index(target_path), target_path
            except ValueError:
                pass

            # Check if the target matches a site shape label.  Sites are stored
            # as shapes with the SITE flag in the builder.  We return a sentinel
            # target_index of 0 here; the actual site name will be resolved by
            # the SITE branch in ``_init_actuators`` via ``site_label_to_name``.
            for i, label in enumerate(builder.shape_label):
                if label == target_path and (builder.shape_flags[i] & ShapeFlags.SITE):
                    return int(SolverMuJoCo.TrnType.SITE), 0, target_path

            return -1, -1, target_path

        def resolve_joint_dof_label(_: str, context: dict[str, Any]):
            """For each DOF, return the prim path(s) of the DOF(s).

            The returned list length must match the joint's DOF count:

            - PhysicsRevoluteJoint / PhysicsPrismaticJoint: 1 DOF → [prim_path]
            - PhysicsFixedJoint: 0 DOFs → [] (empty list, no DOFs to name)
            - PhysicsSphericalJoint: 3 DOFs → [prim_path:rotX, prim_path:rotY, prim_path:rotZ]
            - PhysicsJoint (D6): N DOFs → one entry per free axis, determined from limit attributes

            Args:
                _: The attribute name (unused).
                context: A dictionary containing at least a ``"prim"`` key with the USD prim
                    for the joint being processed.

            Returns:
                A list of DOF name strings whose length matches the joint's DOF count.
            """
            prim = context["prim"]
            prim_type = prim.GetTypeName()
            prim_path = str(prim.GetPath())

            if prim_type in ["PhysicsRevoluteJoint", "PhysicsPrismaticJoint"]:
                return [prim_path]

            if prim_type == "PhysicsFixedJoint":
                return []

            if prim_type == "PhysicsSphericalJoint":
                # Spherical (ball) joints always have 3 rotational DOFs
                return [f"{prim_path}:rotX", f"{prim_path}:rotY", f"{prim_path}:rotZ"]

            if prim_type == "PhysicsJoint":
                # Determine free axes from limit attributes on the prim.
                # An axis is a DOF when its limit low < high.
                # Linear axes are enumerated first, then angular, to match the DOF
                # ordering used by add_joint_d6 (linear_axes before angular_axes).
                dof_names = []
                for axis_name in ["transX", "transY", "transZ", "rotX", "rotY", "rotZ"]:
                    low_attr = prim.GetAttribute(f"limit:{axis_name}:physics:low")
                    high_attr = prim.GetAttribute(f"limit:{axis_name}:physics:high")
                    if low_attr and high_attr:
                        low = low_attr.Get()
                        high = high_attr.Get()
                        if low is not None and high is not None and low < high:
                            dof_names.append(f"{prim_path}:{axis_name}")
                return dof_names

            warnings.warn(f"Unsupported joint type for DOF name resolution: {prim_type}", NewtonWarning, stacklevel=2)
            return []

        # First we get a list of all joint DOF names from USD
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="joint_dof_label",
                frequency=AttributeFrequency.JOINT_DOF,
                assignment=AttributeAssignment.MODEL,
                dtype=str,
                default="",
                namespace="mujoco",
                usd_attribute_name="*",
                usd_value_transformer=resolve_joint_dof_label,
            )
        )

        # Then we resolve each USD actuator transmission target from its mjc:target path.
        # If target resolution is not possible yet (for example tendon target parsed later),
        # we preserve sentinel values and resolve deterministically in _init_actuators
        # using actuator_target_label.
        def resolve_actuator_transmission_type(_: str, context: dict[str, Any]) -> int:
            """Resolve transmission type for a USD actuator prim from its target path."""
            prim = context["prim"]
            trntype, _target_idx, _target_path = resolve_actuator_target(prim)
            if trntype < 0:
                return int(SolverMuJoCo.TrnType.JOINT)
            return trntype

        def resolve_actuator_target_label(_: str, context: dict[str, Any]) -> str:
            """Resolve target path label for a USD actuator prim."""
            return resolve_actuator_target_path(context["prim"])

        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_trnid",
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.vec2i,
                default=wp.vec2i(-1, -1),
                namespace="mujoco",
                reference_value_transformer=_remap_actuator_trnid,
            )
        )

        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_target_label",
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=str,
                default="",
                namespace="mujoco",
                usd_attribute_name="*",
                usd_value_transformer=resolve_actuator_target_label,
            )
        )

        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_articulation",
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=-1,
                namespace="mujoco",
                references="articulation",
            )
        )

        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_label",
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=str,
                default="",
                namespace="mujoco",
                mjcf_attribute_name="name",
                usd_attribute_name="*",
                usd_value_transformer=resolve_prim_name,
            )
        )

        def parse_tristate(value: Any, _context: dict[str, Any] | None = None) -> int:
            """Parse MuJoCo tri-state values to int.

            Accepts ``"false"``, ``"true"``, and ``"auto"`` (or their numeric
            equivalents ``0``, ``1``, and ``2``) and returns the corresponding
            integer code expected by MuJoCo custom attributes.
            """
            return SolverMuJoCo._parse_named_int(value, {"false": 0, "true": 1, "auto": 2})

        def parse_presence(_value: str, _context: dict[str, Any] | None = None) -> int:
            """Return 1 to indicate the attribute was explicitly present in the MJCF."""
            return 1

        # Compiler option (frequency ONCE for single value shared across all worlds)
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="autolimits",
                frequency=AttributeFrequency.ONCE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.bool,
                default=True,  # MuJoCo default: true
                namespace="mujoco",
                mjcf_value_transformer=parse_bool,
            )
        )

        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_trntype",
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=int(SolverMuJoCo.TrnType.JOINT),
                namespace="mujoco",
                mjcf_attribute_name="trntype",
                mjcf_value_transformer=parse_trntype,
                usd_attribute_name="*",
                usd_value_transformer=resolve_actuator_transmission_type,
            )
        )

        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_dyntype",
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=int(_ActuatorDynamicsType.NONE),
                namespace="mujoco",
                mjcf_attribute_name="dyntype",
                mjcf_value_transformer=parse_dyntype,
                usd_attribute_name="mjc:dynType",
                usd_value_transformer=parse_dyntype,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_gaintype",
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=int(_ActuatorGainType.FIXED),
                namespace="mujoco",
                mjcf_attribute_name="gaintype",
                mjcf_value_transformer=parse_gaintype,
                usd_attribute_name="mjc:gainType",
                usd_value_transformer=parse_gaintype,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_biastype",
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=int(_ActuatorBiasType.NONE),
                namespace="mujoco",
                mjcf_attribute_name="biastype",
                mjcf_value_transformer=parse_biastype,
                usd_attribute_name="mjc:biasType",
                usd_value_transformer=parse_biastype,
            )
        )

        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_world",
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=-1,
                namespace="mujoco",
                references="world",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_ctrllimited",
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=2,
                namespace="mujoco",
                mjcf_attribute_name="ctrllimited",
                mjcf_value_transformer=parse_tristate,
                usd_attribute_name="*",
                usd_value_transformer=transform_ctrllimited,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_forcelimited",
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=2,
                namespace="mujoco",
                mjcf_attribute_name="forcelimited",
                mjcf_value_transformer=parse_tristate,
                usd_attribute_name="*",
                usd_value_transformer=make_usd_limited_transformer("mjc:forceLimited", "mjc:forceRange"),
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_ctrlrange",
                notify_flags=ModelFlags.ACTUATOR_PROPERTIES,
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.vec2,
                default=wp.vec2(0.0, 0.0),
                namespace="mujoco",
                mjcf_attribute_name="ctrlrange",
                usd_attribute_name="*",
                usd_value_transformer=transform_ctrlrange,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_has_ctrlrange",
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=0,
                namespace="mujoco",
                mjcf_attribute_name="ctrlrange",
                mjcf_value_transformer=parse_presence,
                usd_attribute_name="*",
                usd_value_transformer=transform_has_ctrlrange,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_forcerange",
                notify_flags=ModelFlags.ACTUATOR_PROPERTIES,
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.vec2,
                default=wp.vec2(0.0, 0.0),
                namespace="mujoco",
                mjcf_attribute_name="forcerange",
                usd_attribute_name="*",
                usd_value_transformer=make_usd_range_transformer("mjc:forceRange"),
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_has_forcerange",
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=0,
                namespace="mujoco",
                mjcf_attribute_name="forcerange",
                mjcf_value_transformer=parse_presence,
                usd_attribute_name="*",
                usd_value_transformer=make_usd_has_range_transformer("mjc:forceRange"),
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_gear",
                notify_flags=ModelFlags.ACTUATOR_PROPERTIES,
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.types.vector(length=6, dtype=wp.float32),
                default=wp.types.vector(length=6, dtype=wp.float32)(1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                namespace="mujoco",
                mjcf_attribute_name="gear",
                usd_attribute_name="mjc:gear",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_damping",
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="mujoco",
                mjcf_attribute_name="damping",
                mjcf_value_transformer=parse_actuator_damping,
                usd_attribute_name="mjc:damping",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_dampingpoly",
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.vec2,
                default=wp.vec2(0.0, 0.0),
                namespace="mujoco",
                mjcf_attribute_name="damping",
                mjcf_value_transformer=parse_actuator_dampingpoly,
                usd_attribute_name="mjc:dampingPoly",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_armature",
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="mujoco",
                mjcf_attribute_name="armature",
                usd_attribute_name="mjc:armature",
            )
        )

        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_cranklength",
                notify_flags=ModelFlags.ACTUATOR_PROPERTIES,
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="mujoco",
                mjcf_attribute_name="cranklength",
            )
        )

        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_dynprm",
                notify_flags=ModelFlags.ACTUATOR_PROPERTIES,
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=vec10,
                default=vec10(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                namespace="mujoco",
                mjcf_attribute_name="dynprm",
                usd_attribute_name="mjc:dynPrm",
            )
        )

        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_gainprm",
                notify_flags=ModelFlags.ACTUATOR_PROPERTIES,
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=vec10,
                default=vec10(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                namespace="mujoco",
                mjcf_attribute_name="gainprm",
                usd_attribute_name="mjc:gainPrm",
            )
        )

        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_biasprm",
                notify_flags=ModelFlags.ACTUATOR_PROPERTIES,
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=vec10,
                default=vec10(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                namespace="mujoco",
                mjcf_attribute_name="biasprm",
                usd_attribute_name="mjc:biasPrm",
            )
        )

        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_actlimited",
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=2,
                namespace="mujoco",
                mjcf_attribute_name="actlimited",
                mjcf_value_transformer=parse_tristate,
                usd_attribute_name="*",
                usd_value_transformer=make_usd_limited_transformer("mjc:actLimited", "mjc:actRange"),
            )
        )

        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_actrange",
                notify_flags=ModelFlags.ACTUATOR_PROPERTIES,
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.vec2,
                default=wp.vec2(0.0, 0.0),
                namespace="mujoco",
                mjcf_attribute_name="actrange",
                usd_attribute_name="*",
                usd_value_transformer=make_usd_range_transformer("mjc:actRange"),
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_has_actrange",
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=0,
                namespace="mujoco",
                mjcf_attribute_name="actrange",
                mjcf_value_transformer=parse_presence,
                usd_attribute_name="*",
                usd_value_transformer=make_usd_has_range_transformer("mjc:actRange"),
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_lengthrange",
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.vec2,
                default=wp.vec2(0.0, 0.0),
                namespace="mujoco",
                mjcf_attribute_name="lengthrange",
                usd_attribute_name="*",
                usd_value_transformer=make_usd_range_transformer("mjc:lengthRange"),
            )
        )

        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_actdim",
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=-1,
                namespace="mujoco",
                mjcf_attribute_name="actdim",
                usd_attribute_name="mjc:actDim",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_ctrlspec",
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=0,
                namespace="mujoco",
                usd_attribute_name="mjc:ctrlSpec",
            )
        )

        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="actuator_actearly",
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.bool,
                default=False,
                namespace="mujoco",
                mjcf_attribute_name="actearly",
                mjcf_value_transformer=parse_bool,
                usd_attribute_name="mjc:actEarly",
                usd_value_transformer=parse_bool,
            )
        )

        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="ctrl",
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.CONTROL,
                dtype=wp.float32,
                default=0.0,
                namespace="mujoco",
            )
        )

        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="ctrl_source",
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=int(SolverMuJoCo.CtrlSource.CTRL_DIRECT),
                namespace="mujoco",
            )
        )
        # Actuator kind (position/velocity/general), classified once at import.
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="ctrl_type",
                frequency="mujoco:actuator",
                assignment=AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=int(SolverMuJoCo.CtrlType.GENERAL),
                namespace="mujoco",
            )
        )
        # endregion actuator attributes

        # region tendon attributes
        # --- Fixed Tendon attributes (variable-length, from MJCF <tendon><fixed> tag) ---
        # Fixed tendons compute length as a linear combination of joint positions.
        # Only tendons from the template world are used; MuJoCo replicates them across worlds.

        # Tendon-level attributes (one per tendon)
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_world",
                frequency="mujoco:tendon",
                dtype=wp.int32,
                default=0,
                namespace="mujoco",
                references="world",
            )
        )

        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_stiffness",
                notify_flags=ModelFlags.TENDON_PROPERTIES,
                frequency="mujoco:tendon",
                dtype=wp.float32,
                default=0.0,
                namespace="mujoco",
                mjcf_attribute_name="stiffness",
                usd_attribute_name="mjc:stiffness",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_damping",
                notify_flags=ModelFlags.TENDON_PROPERTIES,
                frequency="mujoco:tendon",
                dtype=wp.float32,
                default=0.0,
                namespace="mujoco",
                mjcf_attribute_name="damping",
                usd_attribute_name="mjc:damping",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_frictionloss",
                notify_flags=ModelFlags.TENDON_PROPERTIES,
                frequency="mujoco:tendon",
                dtype=wp.float32,
                default=0.0,
                namespace="mujoco",
                mjcf_attribute_name="frictionloss",
                usd_attribute_name="mjc:frictionloss",
            )
        )

        def resolve_context_builder(context: dict[str, Any]) -> ModelBuilder:
            """Resolve builder from transformer context, falling back to current builder."""
            context_builder = context.get("builder")
            if isinstance(context_builder, ModelBuilder):
                return context_builder
            return builder

        def resolve_tendon_joint_adr(_: Any, context: dict[str, Any]) -> int:
            context_builder = resolve_context_builder(context)
            tendon_joint_attr = context_builder.custom_attributes.get("mujoco:tendon_joint")
            if tendon_joint_attr is None or not isinstance(tendon_joint_attr.values, list):
                return 0
            return len(tendon_joint_attr.values)

        def resolve_tendon_joint_num(_: Any, context: dict[str, Any]) -> int:
            context_builder = resolve_context_builder(context)
            joint_entries = cls._parse_mjc_fixed_tendon_joint_entries(context["prim"], context_builder)
            return len(joint_entries)

        def resolve_tendon_wrap_adr(_: Any, context: dict[str, Any]) -> int:
            return resolve_context_builder(context)._custom_frequency_counts.get("mujoco:tendon_wrap", 0)

        def resolve_tendon_wrap_num(_: Any, context: dict[str, Any]) -> int:
            try:
                return len(cls._parse_mjc_spatial_tendon_wrap_rows(context["prim"], context))
            except ValueError:
                # The wrap-row expander emits the warning once per invalid tendon.
                return 0

        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_articulation",
                frequency="mujoco:tendon",
                dtype=wp.int32,
                default=-1,
                namespace="mujoco",
                references="articulation",
            )
        )

        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_limited",
                frequency="mujoco:tendon",
                dtype=wp.int32,
                default=2,  # 0=false, 1=true, 2=auto
                namespace="mujoco",
                mjcf_attribute_name="limited",
                mjcf_value_transformer=parse_tristate,
                usd_attribute_name="mjc:limited",
                usd_value_transformer=parse_tristate,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_range",
                notify_flags=ModelFlags.TENDON_PROPERTIES,
                frequency="mujoco:tendon",
                dtype=wp.vec2,
                default=wp.vec2(0.0, 0.0),
                namespace="mujoco",
                mjcf_attribute_name="range",
                usd_attribute_name="mjc:range:min",
                usd_value_transformer=make_usd_range_transformer("mjc:range"),
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_margin",
                notify_flags=ModelFlags.TENDON_PROPERTIES,
                frequency="mujoco:tendon",
                dtype=wp.float32,
                default=0.0,
                namespace="mujoco",
                mjcf_attribute_name="margin",
                usd_attribute_name="mjc:margin",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_solref_limit",
                notify_flags=ModelFlags.TENDON_PROPERTIES,
                frequency="mujoco:tendon",
                dtype=wp.vec2,
                default=wp.vec2(0.02, 1.0),
                namespace="mujoco",
                mjcf_attribute_name="solreflimit",
                usd_attribute_name="mjc:solreflimit",
            )
        )
        for name in ("tendon_limit_ke", "tendon_limit_kd"):
            builder.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name=name,
                    frequency="mujoco:tendon",
                    dtype=wp.float32,
                    default=0.0,
                    namespace="mujoco",
                    notify_flags=ModelFlags.TENDON_PROPERTIES,
                )
            )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_solref_limit_mode",
                notify_flags=ModelFlags.TENDON_PROPERTIES,
                frequency="mujoco:tendon",
                dtype=wp.int32,
                # Reuse the joint-limit authoring modes for tendon gain provenance.
                default=SOLREF_MODE_RAW,
                namespace="mujoco",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_solimp_limit",
                notify_flags=ModelFlags.TENDON_PROPERTIES,
                frequency="mujoco:tendon",
                dtype=vec5,
                default=vec5(0.9, 0.95, 0.001, 0.5, 2.0),
                namespace="mujoco",
                mjcf_attribute_name="solimplimit",
                usd_attribute_name="mjc:solimplimit",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_solref_friction",
                notify_flags=ModelFlags.TENDON_PROPERTIES,
                frequency="mujoco:tendon",
                dtype=wp.vec2,
                default=wp.vec2(0.02, 1.0),
                namespace="mujoco",
                mjcf_attribute_name="solreffriction",
                usd_attribute_name="mjc:solreffriction",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_solimp_friction",
                notify_flags=ModelFlags.TENDON_PROPERTIES,
                frequency="mujoco:tendon",
                dtype=vec5,
                default=vec5(0.9, 0.95, 0.001, 0.5, 2.0),
                namespace="mujoco",
                mjcf_attribute_name="solimpfriction",
                usd_attribute_name="mjc:solimpfriction",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_armature",
                notify_flags=ModelFlags.TENDON_PROPERTIES,
                frequency="mujoco:tendon",
                dtype=wp.float32,
                default=0.0,
                namespace="mujoco",
                mjcf_attribute_name="armature",
                usd_attribute_name="mjc:armature",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_springlength",
                frequency="mujoco:tendon",
                dtype=wp.vec2,
                default=wp.vec2(-1.0, -1.0),  # -1 means use default (model length)
                namespace="mujoco",
                mjcf_attribute_name="springlength",
                usd_attribute_name="mjc:springlength",
            )
        )
        # Addressing into joint arrays (one per tendon)
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_joint_adr",
                frequency="mujoco:tendon",
                dtype=wp.int32,
                default=0,
                namespace="mujoco",
                references="mujoco:tendon_joint",  # Offset by joint entry count during merge
                usd_attribute_name="*",
                usd_value_transformer=resolve_tendon_joint_adr,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_joint_num",
                frequency="mujoco:tendon",
                dtype=wp.int32,
                default=0,
                namespace="mujoco",
                usd_attribute_name="*",
                usd_value_transformer=resolve_tendon_joint_num,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_actuator_force_range",
                notify_flags=ModelFlags.TENDON_PROPERTIES,
                frequency="mujoco:tendon",
                dtype=wp.vec2,
                default=wp.vec2(0.0, 0.0),
                namespace="mujoco",
                mjcf_attribute_name="actuatorfrcrange",
                usd_attribute_name="mjc:actuatorfrcrange:min",
                usd_value_transformer=make_usd_range_transformer("mjc:actuatorfrcrange"),
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_actuator_force_limited",
                frequency="mujoco:tendon",
                dtype=wp.int32,
                default=2,  # 0=false, 1=true, 2=auto
                namespace="mujoco",
                mjcf_attribute_name="actuatorfrclimited",
                mjcf_value_transformer=parse_tristate,
                usd_attribute_name="mjc:actuatorfrclimited",
                usd_value_transformer=parse_tristate,
            )
        )
        # Tendon names (string attribute - stored as list[str], not warp array)
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_label",
                frequency="mujoco:tendon",
                dtype=str,
                default="",
                namespace="mujoco",
                mjcf_attribute_name="name",
                usd_attribute_name="*",
                usd_value_transformer=resolve_prim_name,
            )
        )

        # Joint arrays (one entry per joint in a fixed tendon's linear combination)
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_joint",
                frequency="mujoco:tendon_joint",
                dtype=wp.int32,
                default=-1,
                namespace="mujoco",
                references="joint",  # Offset by joint count during merge
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_joint_dof",
                frequency="mujoco:tendon_joint",
                dtype=wp.int32,
                default=-1,
                namespace="mujoco",
                references="joint_dof",  # Offset by DOF count during merge
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_joint_articulation",
                frequency="mujoco:tendon_joint",
                dtype=wp.int32,
                default=-1,
                namespace="mujoco",
                references="articulation",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_coef",
                frequency="mujoco:tendon_joint",
                dtype=wp.float32,
                default=0.0,
                namespace="mujoco",
                mjcf_attribute_name="coef",
            )
        )
        _register_equality_tendon_attributes(builder)
        # endregion tendon attributes

        # --- Spatial tendon attributes ---
        # Tendon type distinguishes fixed (0) from spatial (1) tendons.
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_type",
                frequency="mujoco:tendon",
                dtype=wp.int32,
                default=0,
                namespace="mujoco",
                usd_attribute_name="*",
                usd_value_transformer=lambda _, context: cls._mjc_tendon_type(context["prim"]),
            )
        )
        # Addressing into wrap path arrays (one per tendon, used by spatial tendons)
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_wrap_adr",
                frequency="mujoco:tendon",
                dtype=wp.int32,
                default=0,
                namespace="mujoco",
                references="mujoco:tendon_wrap",
                usd_attribute_name="*",
                usd_value_transformer=resolve_tendon_wrap_adr,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_wrap_num",
                frequency="mujoco:tendon",
                dtype=wp.int32,
                default=0,
                namespace="mujoco",
                usd_attribute_name="*",
                usd_value_transformer=resolve_tendon_wrap_num,
            )
        )

        # Wrap path arrays (one entry per wrap element in a spatial tendon's path)
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_wrap_type",
                frequency="mujoco:tendon_wrap",
                dtype=wp.int32,
                default=0,  # 0=site, 1=geom, 2=pulley
                namespace="mujoco",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_wrap_articulation",
                frequency="mujoco:tendon_wrap",
                dtype=wp.int32,
                default=-1,
                namespace="mujoco",
                references="articulation",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_wrap_shape",
                frequency="mujoco:tendon_wrap",
                dtype=wp.int32,
                default=-1,
                namespace="mujoco",
                references="shape",  # Offset by shape count during merge
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_wrap_sidesite",
                frequency="mujoco:tendon_wrap",
                dtype=wp.int32,
                default=-1,
                namespace="mujoco",
                references="shape",  # Offset by shape count during merge
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tendon_wrap_prm",
                frequency="mujoco:tendon_wrap",
                dtype=wp.float32,
                default=0.0,
                namespace="mujoco",
            )
        )

    def _init_flexes(self, model: Model, spec: Any, shape_mapping: dict[int, str], particles: np.ndarray) -> list[Any]:
        """
        Initialize MuJoCo flexes from Newton particles and their tetrahedra, triangles, and springs.

        Elements with at least one :attr:`~newton.ParticleFlags.ACTIVE` particle are converted.
        Each of their particles becomes a body at its initial position with three slide joints;
        massless or inactive ones become static bodies that the solver places at ``particle_q``
        in each world. Particles of no converted element get no body. Elements assigned to a
        ``mujoco:flex`` row by :func:`~newton.solvers.mujoco.add_flex` form that flex. The
        remaining elements of each dimension form one flex with the default settings, skipping
        triangles whose particles all belong to a tetrahedral flex. Negative ``young``,
        ``edgestiffness``, ``edgedamping``, ``radius``, and sliding ``friction`` values are derived
        from the Newton model; with the discrete integrator, springs with stiffness get
        ``edgeequality`` instead of edge stiffness and damping. Flexes collide with each other
        and with shapes flagged :attr:`~newton.ShapeFlags.COLLIDE_PARTICLES`, and with themselves
        when ``selfcollide`` is set. Springs whose particles all belong to a 2D or 3D flex form a
        separate flex that does not collide. Flexes with ``edgeequality`` get a MuJoCo flex
        equality constraint on their edge lengths.

        Args:
            model: The Newton model.
            spec: The MuJoCo spec to add flexes to.
            shape_mapping: Mapping from Newton shape index to MuJoCo geom name.
            particles: Newton particle indices of the template world.

        Returns:
            The MuJoCo body of each particle in ``particles``, or ``None`` if it has none.
        """
        if len(particles) == 0:
            return []
        mujoco, _ = self.import_mujoco()
        converted = flex._converted_elements(model)

        # Reserve a mask bit that no geom uses as contype. Flexes use it as both masks, so they
        # collide with each other and with geoms that carry it in their conaffinity, which
        # leaves rigid filtering unchanged.
        used = 0
        for geom in spec.geoms:
            used |= geom.contype & 0xFFFFFFFF
        free = ~used & 0xFFFFFFFF
        if not free:
            raise ValueError("MuJoCo flexes need a collision bit that no geom uses as contype.")
        bit = mujoco_mask_to_signed(free & -free)
        shape_flags = model.shape_flags.numpy()
        particle_geoms = {
            name for shape, name in shape_mapping.items() if shape_flags[shape] & ShapeFlags.COLLIDE_PARTICLES
        }
        for geom in spec.geoms:
            mask = geom.conaffinity | bit if geom.name in particle_geoms else geom.conaffinity & ~bit
            geom.conaffinity = mujoco_mask_to_signed(mask)

        q = model.particle_q.numpy()[particles]
        mass = model.particle_mass.numpy()[particles]
        radius = model.particle_radius.numpy()[particles]
        simulated = (mass > 0.0) & (model.particle_flags.numpy()[particles] & int(ParticleFlags.ACTIVE) != 0)
        bodies = []
        for i, p in enumerate(particles):
            if not self._flex_particles[p]:
                bodies.append(None)
                continue
            body = spec.worldbody.add_body(name=f"particle_{p}", pos=q[i])
            if simulated[i]:
                body.mass = mass[i]
                body.ipos = [0.0, 0.0, 0.0]
                # Slide joints only, so rotational inertia is unused; MuJoCo just requires it to be positive.
                body.inertia = [max(0.4 * mass[i] * radius[i] ** 2, 1.0e-10)] * 3
                body.explicitinertial = True
                for axis in np.eye(3):
                    body.add_joint(type=mujoco.mjtJoint.mjJNT_SLIDE, axis=axis)
            bodies.append(body)

        attrs = getattr(model, "mujoco", None)
        flex_count = model.custom_frequency_counts.get("mujoco:flex", 0)
        rows = {name: getattr(attrs, f"flex_{name}") for name in flex.FLEX_ATTRIBUTES} if flex_count else {}
        rows = {name: values if isinstance(values, list) else values.numpy() for name, values in rows.items()}
        defaults = {
            name: default if dtype is str else np.array(default)
            for name, (dtype, default) in flex.FLEX_ATTRIBUTES.items()
        }
        element_materials = {3: model.tet_materials, 2: model.tri_materials, 1: None}
        local = np.full(model.particle_count, -1, dtype=np.int64)
        local[particles] = np.arange(len(particles))
        claimed = np.zeros(model.particle_count, dtype=bool)
        for source, (elems, convert) in converted.items():
            dim, attribute, _, _ = flex.ELEMENTS[source]
            materials = element_materials[dim]
            owner = getattr(attrs, attribute).numpy() if flex_count else np.full(len(elems), -1)
            selected = convert & np.all(local[elems] >= 0, axis=1)
            # Elements whose particles all belong to a higher-dimensional flex already collide through it.
            covered = np.all(claimed[elems], axis=1)
            groups = [(row, selected & (owner == row)) for row in np.unique(owner[selected & (owner >= 0)])]
            unowned = selected & (owner < 0)
            if dim == 2:
                # Surface triangles of a tetrahedral mesh would duplicate its 3D flex.
                unowned &= ~covered
            if dim == 1:
                # Cloth springs form a separate flex that does not collide, since
                # colliding with the cloth flex over the same particles would push the cloth apart.
                groups.append((-1, unowned & covered))
                unowned &= ~covered
            groups.append((-1, unowned))
            for row, keep in groups:
                if not np.any(keep):
                    continue
                collide = dim > 1 or not np.all(covered[keep])
                params = defaults if row < 0 else {name: values[row] for name, values in rows.items()}
                claimed[elems[keep]] = True
                verts = np.unique(elems[keep])

                mj_flex = spec.add_flex()
                mj_flex.name = params["label"] or f"flex_{len(spec.flexes) - 1}"
                mj_flex.dim = dim
                mj_flex.vertbody = [bodies[i].name for i in local[verts]]
                mj_flex.elem = np.searchsorted(verts, elems[keep]).ravel().tolist()
                mj_flex.contype = bit if collide else 0
                mj_flex.conaffinity = bit if collide else 0
                mj_flex.selfcollide = int(params["selfcollide"])
                mj_flex.radius = params["radius"] if params["radius"] >= 0.0 else radius[local[verts]].max()
                mj_flex.friction = params["friction"]
                if params["friction"][0] < 0.0:
                    mj_flex.friction[0] = model.particle_mu
                for name in ("damping", "margin", "gap", "solref", "solimp"):
                    setattr(mj_flex, name, params[name])
                if dim == 2:
                    mj_flex.thickness = params["thickness"]
                    mj_flex.elastic2d = int(params["elastic2d"])
                edgeequality = bool(params["edgeequality"])
                if dim == 1:
                    # MuJoCo's discrete integrator rejects edge stiffness and damping in favor of edge constraints.
                    discrete = spec.option.integrator == mujoco.mjtIntegrator.mjINT_DISCRETE
                    for name, values in (
                        ("edgestiffness", model.spring_stiffness),
                        ("edgedamping", model.spring_damping),
                    ):
                        value = params[name]
                        if value < 0.0 and discrete:
                            stiff = values.numpy()[keep] > 0.0
                            if name == "edgestiffness" and stiff.any():
                                edgeequality = True
                                if not stiff.all():
                                    warnings.warn(
                                        "A MuJoCo flex constrains all of its edges, including springs without "
                                        "stiffness. Use newton.solvers.mujoco.add_flex to split them into "
                                        "separate flexes.",
                                        NewtonWarning,
                                        stacklevel=_external_warning_stacklevel(),
                                    )
                            value = 0.0
                        elif value < 0.0:
                            value = flex._uniform(values.numpy()[keep], name)
                        setattr(mj_flex, name, value)
                if edgeequality:
                    # MuJoCo rejects edge stiffness together with edge constraints.
                    mj_flex.edgestiffness = 0.0
                    equality = spec.add_equality(type=mujoco.mjtEq.mjEQ_FLEX)
                    equality.name1 = mj_flex.name
                if params["young"] >= 0.0:
                    mj_flex.young, mj_flex.poisson = params["young"], params["poisson"]
                elif materials is not None:
                    # Newton materials store Lame parameters (mu, lambda) in their first two columns.
                    mu, lam = flex._uniform(materials.numpy()[keep, :2], f"{dim}D element material")
                    if mu + lam > 0.0:
                        mj_flex.young = mu * (3.0 * lam + 2.0 * mu) / (mu + lam)
                        mj_flex.poisson = lam / (2.0 * (mu + lam))

        return bodies

    def _init_pairs(
        self, model: Model, spec: Any, shape_mapping: dict[int, str], template_world: int
    ) -> list[tuple[Any, int]]:
        """
        Initialize MuJoCo contact pairs from custom attributes.

        Pairs belonging to the template world and global pairs (world < 0) are
        added to the MuJoCo spec. MuJoCo will replicate these pairs across all
        worlds automatically.

        Every ``spec.add_pair()`` records the Newton row that produced it, which
        becomes the :attr:`mjc_pair_to_newton_pair` lookup. Recording the row here
        is what makes a row that is skipped (invalid or unmapped geoms) a no-op for
        the row mapping instead of a shift in every later one.

        Args:
            model: The Newton model.
            spec: The MuJoCo spec to add pairs to.
            shape_mapping: Mapping from Newton shape index to MuJoCo geom name.
            template_world: The world index to use as the template (typically first_group).

        Returns:
            ``(mjc_pair, newton_pair)`` entries for each compiled pair.
        """
        mjc_pairs: list[tuple[Any, int]] = []
        pair_count = model.custom_frequency_counts.get("mujoco:pair", 0)
        if pair_count == 0:
            return mjc_pairs

        mujoco_attrs = model.mujoco

        def get_numpy(name):
            attr = getattr(mujoco_attrs, name, None)
            return attr.numpy() if attr is not None else None

        pair_world = get_numpy("pair_world")
        pair_geom1 = get_numpy("pair_geom1")
        pair_geom2 = get_numpy("pair_geom2")
        if pair_world is None or pair_geom1 is None or pair_geom2 is None:
            return mjc_pairs

        pair_condim = get_numpy("pair_condim")
        pair_solref = get_numpy("pair_solref")
        pair_solreffriction = get_numpy("pair_solreffriction")
        pair_solimp = get_numpy("pair_solimp")
        pair_margin = get_numpy("pair_margin")
        pair_gap = get_numpy("pair_gap")
        pair_friction = get_numpy("pair_friction")

        for i in range(pair_count):
            # Only include pairs from the template world or global pairs (world < 0)
            pw = int(pair_world[i])
            if pw != template_world and pw >= 0:
                continue

            # Map Newton shape indices to MuJoCo geom names
            newton_shape1 = int(pair_geom1[i])
            newton_shape2 = int(pair_geom2[i])

            # Skip invalid pairs
            if newton_shape1 < 0 or newton_shape2 < 0:
                continue

            geom_name1 = shape_mapping.get(newton_shape1)
            geom_name2 = shape_mapping.get(newton_shape2)

            if geom_name1 is None or geom_name2 is None:
                warnings.warn(
                    f"Skipping pair {i}: Newton shapes ({newton_shape1}, {newton_shape2}) "
                    f"not found in MuJoCo shape mapping.",
                    NewtonWarning,
                    stacklevel=2,
                )
                continue

            # Build pair kwargs
            pair_kwargs: dict[str, Any] = {
                "geomname1": geom_name1,
                "geomname2": geom_name2,
            }

            if pair_condim is not None:
                pair_kwargs["condim"] = int(pair_condim[i])
            if pair_solref is not None:
                pair_kwargs["solref"] = pair_solref[i].tolist()
            if pair_solreffriction is not None:
                pair_kwargs["solreffriction"] = pair_solreffriction[i].tolist()
            if pair_solimp is not None:
                pair_kwargs["solimp"] = pair_solimp[i].tolist()
            if pair_margin is not None:
                pair_kwargs["margin"] = float(pair_margin[i])
            if pair_gap is not None:
                pair_kwargs["gap"] = float(pair_gap[i])
            if pair_friction is not None:
                pair_kwargs["friction"] = pair_friction[i].tolist()

            mjc_pair = spec.add_pair(**pair_kwargs)
            mjc_pairs.append((mjc_pair, i))

        return mjc_pairs

    @staticmethod
    def _validate_tendon_attributes(model: Model) -> tuple[int, int, int]:
        """
        Validate that all tendon attributes have consistent lengths.

        Args:
            model: The Newton model to validate.

        Returns:
            tuple[int, int, int]: (tendon_count, joint_entry_count, wrap_entry_count).

        Raises:
            ValueError: If tendon attributes have inconsistent lengths.
        """
        mujoco_attrs = getattr(model, "mujoco", None)
        if mujoco_attrs is None:
            return 0, 0, 0

        # Tendon-level attributes
        tendon_attr_names = [
            "tendon_world",
            "tendon_type",
            "tendon_stiffness",
            "tendon_damping",
            "tendon_frictionloss",
            "tendon_limited",
            "tendon_range",
            "tendon_margin",
            "tendon_actuator_force_limited",
            "tendon_actuator_force_range",
            "tendon_solref_limit",
            "tendon_limit_ke",
            "tendon_limit_kd",
            "tendon_solref_limit_mode",
            "tendon_solimp_limit",
            "tendon_solref_friction",
            "tendon_solimp_friction",
            "tendon_springlength",
            "tendon_armature",
            "tendon_joint_adr",
            "tendon_joint_num",
            "tendon_wrap_adr",
            "tendon_wrap_num",
        ]

        # If the list above has N parameters then each tendon should have exactly N parameters.
        # Count the number of parameters that we have for each tendon.
        # Each entry in the array of counts should be N.
        # We can then extract the number of unique entries in our array of counts.
        # The number of unique entries should be 1 because every entry should be N.
        # If the number of unique entries is not 1 then we are missing an attribute on at least one tendon.
        tendon_lengths: dict[str, int] = {}
        for name in tendon_attr_names:
            attr = getattr(mujoco_attrs, name, None)
            if attr is not None:
                tendon_lengths[name] = len(attr)
        if not tendon_lengths:
            return 0, 0, 0
        # Check all tendon-level lengths are the same
        unique_tendon_lengths = set(tendon_lengths.values())
        if len(unique_tendon_lengths) > 1:
            raise ValueError(
                f"MuJoCo tendon attributes have inconsistent lengths: {tendon_lengths}. "
                "All tendon-level attributes must have the same number of elements."
            )

        # Compute the number of tendons.
        tendon_count = next(iter(unique_tendon_lengths))

        # Attributes per joint in the tendon that allow the tendon length to
        # be calculated as a linear sum of coefficient and joint position.
        # For each joint in a tendon (specified by joint index) there must be a corresponding coefficient.
        joint_attr_names = ["tendon_joint", "tendon_coef"]
        joint_lengths: dict[str, int] = {}
        for name in joint_attr_names:
            attr = getattr(mujoco_attrs, name, None)
            if attr is not None:
                joint_lengths[name] = len(attr)
        if not joint_lengths:
            joint_entry_count = 0
        else:
            unique_joint_lengths = set(joint_lengths.values())
            if len(unique_joint_lengths) > 1:
                raise ValueError(
                    f"MuJoCo tendon joint attributes have inconsistent lengths: {joint_lengths}. "
                    "All joint-level attributes must have the same number of elements."
                )
            joint_entry_count = next(iter(unique_joint_lengths))
            dof_attr = getattr(mujoco_attrs, "tendon_joint_dof", None)
            if dof_attr is not None and len(dof_attr) not in (0, joint_entry_count):
                joint_lengths["tendon_joint_dof"] = len(dof_attr)
                raise ValueError(
                    f"MuJoCo tendon joint attributes have inconsistent lengths: {joint_lengths}. "
                    "All joint-level attributes must have the same number of elements."
                )

        # Wrap path attributes for spatial tendons
        wrap_attr_names = ["tendon_wrap_type", "tendon_wrap_shape", "tendon_wrap_sidesite", "tendon_wrap_prm"]
        wrap_lengths: dict[str, int] = {}
        for name in wrap_attr_names:
            attr = getattr(mujoco_attrs, name, None)
            if attr is not None:
                wrap_lengths[name] = len(attr)
        if not wrap_lengths:
            wrap_entry_count = 0
        else:
            unique_wrap_lengths = set(wrap_lengths.values())
            if len(unique_wrap_lengths) > 1:
                raise ValueError(
                    f"MuJoCo tendon wrap attributes have inconsistent lengths: {wrap_lengths}. "
                    "All wrap-level attributes must have the same number of elements."
                )
            wrap_entry_count = next(iter(unique_wrap_lengths))

        return tendon_count, joint_entry_count, wrap_entry_count

    def _init_tendons(
        self,
        model: Model,
        spec: Any,
        joint_mapping: dict[int, str],
        shape_mapping: dict[int, str],
        site_mapping: dict[int, str],
        template_world: int,
        joint_axis_mapping: dict[int, list[str]] | None = None,
    ) -> tuple[list[int], list[str]]:
        """
        Initialize MuJoCo fixed and spatial tendons from custom attributes.

        Only tendons belonging to the template world are added to the MuJoCo spec.
        MuJoCo will replicate these tendons across all worlds automatically.

        Args:
            model: The Newton model.
            spec: The MuJoCo spec to add tendons to.
            joint_mapping: Mapping from Newton joint index to MuJoCo joint name.
            shape_mapping: Mapping from Newton shape index to MuJoCo geom name.
            site_mapping: Mapping from Newton shape index (sites) to MuJoCo site name.
            template_world: The world index to use as the template (typically first_group).
            joint_axis_mapping: Optional mapping from Newton joint index to per-axis MuJoCo joint names.

        Returns:
            tuple[list[int], list[str]]: Tuple of (Newton tendon indices, MuJoCo tendon names).
        """

        tendon_count, joint_entry_count, wrap_entry_count = self._validate_tendon_attributes(model)
        if tendon_count == 0:
            return [], []

        mujoco_attrs = model.mujoco

        # Get tendon-level arrays
        tendon_world = mujoco_attrs.tendon_world.numpy()
        tendon_type_attr = getattr(mujoco_attrs, "tendon_type", None)
        tendon_type_np = tendon_type_attr.numpy() if tendon_type_attr is not None else None
        tendon_stiffness = getattr(mujoco_attrs, "tendon_stiffness", None)
        tendon_stiffness_np = tendon_stiffness.numpy() if tendon_stiffness is not None else None
        tendon_damping = getattr(mujoco_attrs, "tendon_damping", None)
        tendon_damping_np = tendon_damping.numpy() if tendon_damping is not None else None
        tendon_frictionloss = getattr(mujoco_attrs, "tendon_frictionloss", None)
        tendon_frictionloss_np = tendon_frictionloss.numpy() if tendon_frictionloss is not None else None
        tendon_limited = getattr(mujoco_attrs, "tendon_limited", None)
        tendon_limited_np = tendon_limited.numpy() if tendon_limited is not None else None
        tendon_range = getattr(mujoco_attrs, "tendon_range", None)
        tendon_range_np = tendon_range.numpy() if tendon_range is not None else None
        tendon_actuator_force_limited = getattr(mujoco_attrs, "tendon_actuator_force_limited", None)
        tendon_actuator_force_limited_np = (
            tendon_actuator_force_limited.numpy() if tendon_actuator_force_limited is not None else None
        )
        tendon_actuator_force_range = getattr(mujoco_attrs, "tendon_actuator_force_range", None)
        tendon_actuator_force_range_np = (
            tendon_actuator_force_range.numpy() if tendon_actuator_force_range is not None else None
        )
        tendon_margin = getattr(mujoco_attrs, "tendon_margin", None)
        tendon_margin_np = tendon_margin.numpy() if tendon_margin is not None else None
        tendon_solref_limit = getattr(mujoco_attrs, "tendon_solref_limit", None)
        tendon_solref_limit_np = tendon_solref_limit.numpy() if tendon_solref_limit is not None else None
        tendon_solimp_limit = getattr(mujoco_attrs, "tendon_solimp_limit", None)
        tendon_solimp_limit_np = tendon_solimp_limit.numpy() if tendon_solimp_limit is not None else None
        tendon_solref_friction = getattr(mujoco_attrs, "tendon_solref_friction", None)
        tendon_solref_friction_np = tendon_solref_friction.numpy() if tendon_solref_friction is not None else None
        tendon_solimp_friction = getattr(mujoco_attrs, "tendon_solimp_friction", None)
        tendon_solimp_friction_np = tendon_solimp_friction.numpy() if tendon_solimp_friction is not None else None
        tendon_armature = getattr(mujoco_attrs, "tendon_armature", None)
        tendon_armature_np = tendon_armature.numpy() if tendon_armature is not None else None
        tendon_springlength = getattr(mujoco_attrs, "tendon_springlength", None)
        tendon_springlength_np = tendon_springlength.numpy() if tendon_springlength is not None else None
        tendon_label_arr = getattr(mujoco_attrs, "tendon_label", None)

        # Fixed tendon arrays
        tendon_joint_adr = mujoco_attrs.tendon_joint_adr.numpy()
        tendon_joint_num = mujoco_attrs.tendon_joint_num.numpy()
        tendon_joint = mujoco_attrs.tendon_joint.numpy() if joint_entry_count > 0 else None
        tendon_joint_dof_attr = getattr(mujoco_attrs, "tendon_joint_dof", None)
        tendon_joint_dof = (
            tendon_joint_dof_attr.numpy()
            if (
                tendon_joint_dof_attr is not None
                and joint_entry_count > 0
                and len(tendon_joint_dof_attr) == joint_entry_count
            )
            else None
        )
        tendon_coef = mujoco_attrs.tendon_coef.numpy() if joint_entry_count > 0 else None

        # Spatial tendon wrap path arrays
        tendon_wrap_adr_np = mujoco_attrs.tendon_wrap_adr.numpy() if wrap_entry_count > 0 else None
        tendon_wrap_num_np = mujoco_attrs.tendon_wrap_num.numpy() if wrap_entry_count > 0 else None
        tendon_wrap_type_np = mujoco_attrs.tendon_wrap_type.numpy() if wrap_entry_count > 0 else None
        tendon_wrap_shape_np = mujoco_attrs.tendon_wrap_shape.numpy() if wrap_entry_count > 0 else None
        tendon_wrap_sidesite_np = mujoco_attrs.tendon_wrap_sidesite.numpy() if wrap_entry_count > 0 else None
        tendon_wrap_prm_np = mujoco_attrs.tendon_wrap_prm.numpy() if wrap_entry_count > 0 else None

        model_joint_type_np = model.joint_type.numpy()
        model_joint_qd_start_np = model.joint_qd_start.numpy()

        # Track which Newton tendon indices are added to MuJoCo and their names
        selected_tendons: list[int] = []
        tendon_names: list[str] = []
        used_tendon_names: set[str] = set()

        for i in range(tendon_count):
            # Only include tendons from the template world or global tendons (world < 0)
            tw = int(tendon_world[i])
            if tw != template_world and tw >= 0:
                continue

            # Resolve tendon label early so it can be included in warnings.
            tendon_label = ""
            if isinstance(tendon_label_arr, list) and i < len(tendon_label_arr):
                tendon_label = str(tendon_label_arr[i]).strip()
            if tendon_label == "":
                tendon_label = f"tendon_{i}"

            ttype = int(tendon_type_np[i]) if tendon_type_np is not None else 0

            # Pre-validate wrapping path before creating the tendon in the spec.
            if ttype == 0:
                # Fixed tendon: build joint wraps list
                joint_start = int(tendon_joint_adr[i])
                joint_num = int(tendon_joint_num[i])
                if joint_num <= 0:
                    warnings.warn(
                        f"Skipping fixed tendon '{tendon_label}' during MuJoCo export because it has no joint wraps.",
                        NewtonWarning,
                        stacklevel=2,
                    )
                    continue

                if joint_start < 0 or joint_start + joint_num > joint_entry_count:
                    warnings.warn(
                        f"Skipping fixed tendon '{tendon_label}': joint range "
                        f"[{joint_start}, {joint_start + joint_num}) "
                        f"out of bounds for joint entries ({joint_entry_count}).",
                        NewtonWarning,
                        stacklevel=2,
                    )
                    continue

                fixed_wraps: list[tuple[str, float]] = []
                for j in range(joint_start, joint_start + joint_num):
                    if tendon_joint is None or tendon_coef is None:
                        break
                    newton_joint = int(tendon_joint[j])
                    dof = int(tendon_joint_dof[j]) if tendon_joint_dof is not None else -1
                    coef = float(tendon_coef[j])
                    if newton_joint < 0 or newton_joint >= len(model_joint_type_np):
                        warnings.warn(
                            f"Skipping joint entry {j} for tendon {i}: invalid joint index {newton_joint}.",
                            NewtonWarning,
                            stacklevel=2,
                        )
                        continue
                    jtype = int(model_joint_type_np[newton_joint])
                    if dof >= 0:
                        if jtype in (JointType.BALL, JointType.FREE, JointType.FIXED):
                            raise ValueError(
                                f"Fixed tendon '{tendon_label}' joint entry {j} targets "
                                f"{JointType(jtype).name.lower()} joint '{model.joint_label[newton_joint]}'; "
                                "MuJoCo fixed tendons require a scalar hinge or slide joint. "
                                "For MJCF hinge endpoints, disable convert_3d_hinge_to_ball_joints."
                            )
                        first_dof = int(model_joint_qd_start_np[newton_joint])
                        dof_count = int(model_joint_qd_start_np[newton_joint + 1]) - first_dof
                        if not first_dof <= dof < first_dof + dof_count:
                            raise ValueError(
                                f"Fixed tendon {i} joint entry {j} selects DoF {dof}, which does not belong to "
                                f"joint '{model.joint_label[newton_joint]}'."
                            )
                        axis_names = joint_axis_mapping.get(newton_joint) if joint_axis_mapping is not None else None
                        if axis_names is not None:
                            joint_name = axis_names[dof - first_dof]
                        elif dof_count == 1:
                            joint_name = joint_mapping.get(newton_joint)
                        else:
                            joint_name = None
                    else:
                        if jtype == JointType.D6:
                            warnings.warn(
                                f"Skipping joint entry {j} for tendon {i}: invalid D6 joint type {newton_joint}.",
                                NewtonWarning,
                                stacklevel=2,
                            )
                            continue
                        joint_name = joint_mapping.get(newton_joint)
                    if joint_name is None:
                        warnings.warn(
                            f"Skipping joint entry {j} for tendon {i}: Newton joint {newton_joint} "
                            f"not found in MuJoCo joint mapping.",
                            NewtonWarning,
                            stacklevel=2,
                        )
                        continue
                    fixed_wraps.append((joint_name, coef))

                if len(fixed_wraps) == 0:
                    warnings.warn(
                        f"Skipping fixed tendon '{tendon_label}' during MuJoCo export "
                        "because no valid joint wraps were resolved.",
                        NewtonWarning,
                        stacklevel=2,
                    )
                    continue

            elif ttype == 1:
                # Spatial tendon: validate wrap path arrays and bounds
                if tendon_wrap_adr_np is None or tendon_wrap_num_np is None:
                    warnings.warn(
                        f"Spatial tendon '{tendon_label}' has no wrap path arrays, skipping.",
                        NewtonWarning,
                        stacklevel=2,
                    )
                    continue

                wrap_start = int(tendon_wrap_adr_np[i])
                wrap_num = int(tendon_wrap_num_np[i])
                if wrap_start < 0 or wrap_num <= 0 or wrap_start + wrap_num > wrap_entry_count:
                    warnings.warn(
                        f"Skipping spatial tendon '{tendon_label}': wrap range "
                        f"[{wrap_start}, {wrap_start + wrap_num}) "
                        f"out of bounds for wrap entries ({wrap_entry_count}).",
                        NewtonWarning,
                        stacklevel=2,
                    )
                    continue

                # Pre-resolve all wrap elements; skip entire tendon if any element fails
                spatial_wraps_valid = True
                for w in range(wrap_start, wrap_start + wrap_num):
                    if tendon_wrap_type_np is None or tendon_wrap_shape_np is None:
                        spatial_wraps_valid = False
                        break
                    wtype = int(tendon_wrap_type_np[w])
                    if wtype == 0:  # site
                        if site_mapping.get(int(tendon_wrap_shape_np[w])) is None:
                            warnings.warn(
                                f"Skipping spatial tendon '{tendon_label}': wrap site at index {w} "
                                f"(shape {int(tendon_wrap_shape_np[w])}) not in site mapping.",
                                NewtonWarning,
                                stacklevel=2,
                            )
                            spatial_wraps_valid = False
                            break
                    elif wtype == 1:  # geom
                        if shape_mapping.get(int(tendon_wrap_shape_np[w])) is None:
                            warnings.warn(
                                f"Skipping spatial tendon '{tendon_label}': wrap geom at index {w} "
                                f"(shape {int(tendon_wrap_shape_np[w])}) not in shape mapping.",
                                NewtonWarning,
                                stacklevel=2,
                            )
                            spatial_wraps_valid = False
                            break
                    elif wtype == 2:  # pulley
                        divisor = float(tendon_wrap_prm_np[w]) if tendon_wrap_prm_np is not None else 0.0
                        if divisor <= 0.0:
                            warnings.warn(
                                f"Skipping spatial tendon '{tendon_label}': pulley at index {w} "
                                f"has non-positive divisor {divisor}.",
                                NewtonWarning,
                                stacklevel=2,
                            )
                            spatial_wraps_valid = False
                            break
                    else:
                        warnings.warn(
                            f"Skipping spatial tendon '{tendon_label}': unknown wrap type {wtype} at index {w}.",
                            NewtonWarning,
                            stacklevel=2,
                        )
                        spatial_wraps_valid = False
                        break
                if not spatial_wraps_valid:
                    continue

            else:
                warnings.warn(
                    f"Skipping tendon '{tendon_label}': unknown tendon type {ttype}.", NewtonWarning, stacklevel=2
                )
                continue

            # Track this tendon only after confirming it can be exported.
            selected_tendons.append(i)

            # Use the label resolved earlier; ensure unique names for the spec.
            tendon_name = _unique_name(tendon_label, used_tendon_names)

            tendon_names.append(tendon_name)
            t = spec.add_tendon()
            t.name = tendon_name

            # Set tendon properties (shared between fixed and spatial)
            if tendon_stiffness_np is not None:
                t.stiffness[0] = tendon_stiffness_np[i]
            if tendon_damping_np is not None:
                t.damping[0] = tendon_damping_np[i]
            if tendon_frictionloss_np is not None:
                t.frictionloss = float(tendon_frictionloss_np[i])
            if tendon_limited_np is not None:
                t.limited = int(tendon_limited_np[i])
            if tendon_range_np is not None:
                t.range = tendon_range_np[i].tolist()
            if tendon_actuator_force_limited_np is not None:
                t.actfrclimited = int(tendon_actuator_force_limited_np[i])
            if tendon_actuator_force_range_np is not None:
                t.actfrcrange = tendon_actuator_force_range_np[i].tolist()
            if tendon_margin_np is not None:
                t.margin = float(tendon_margin_np[i])
            if tendon_armature_np is not None:
                t.armature = float(tendon_armature_np[i])
            if tendon_solref_limit_np is not None:
                t.solref_limit = tendon_solref_limit_np[i].tolist()
            if tendon_solimp_limit_np is not None:
                t.solimp_limit = tendon_solimp_limit_np[i].tolist()
            if tendon_solref_friction_np is not None:
                t.solref_friction = tendon_solref_friction_np[i].tolist()
            if tendon_solimp_friction_np is not None:
                t.solimp_friction = tendon_solimp_friction_np[i].tolist()
            if tendon_springlength_np is not None:
                val = tendon_springlength_np[i]
                has_automatic_length_computation = val[0] == -1.0
                has_dead_zone = val[1] >= val[0]
                if has_automatic_length_computation:
                    t.springlength[0] = -1.0
                    t.springlength[1] = -1.0
                elif has_dead_zone:
                    t.springlength[0] = val[0]
                    t.springlength[1] = val[1]
                else:
                    t.springlength[0] = val[0]
                    t.springlength[1] = val[0]

            # Add wrapping path (all elements pre-validated above)
            if ttype == 0:
                for joint_name, coef in fixed_wraps:
                    t.wrap_joint(joint_name, coef)
            elif ttype == 1:
                for w in range(wrap_start, wrap_start + wrap_num):
                    wtype = int(tendon_wrap_type_np[w])
                    if wtype == 0:
                        t.wrap_site(site_mapping[int(tendon_wrap_shape_np[w])])
                    elif wtype == 1:
                        geom_name = shape_mapping[int(tendon_wrap_shape_np[w])]
                        sidesite_name = ""
                        if tendon_wrap_sidesite_np is not None:
                            sidesite_idx = int(tendon_wrap_sidesite_np[w])
                            if sidesite_idx >= 0:
                                sidesite_name = site_mapping.get(sidesite_idx)
                                if sidesite_name is None:
                                    warnings.warn(
                                        f"Wrap geom {w} for tendon {i} references sidesite "
                                        f"{sidesite_idx} not in site mapping; ignoring sidesite.",
                                        NewtonWarning,
                                        stacklevel=2,
                                    )
                                    sidesite_name = ""
                        t.wrap_geom(geom_name, sidesite_name)
                    elif wtype == 2:
                        t.wrap_pulley(float(tendon_wrap_prm_np[w]))
                    # else: unknown wtype — already rejected during pre-validation

        return selected_tendons, tendon_names

    def _init_actuators(
        self,
        model: Model,
        spec: Any,
        template_world: int,
        actuator_args: dict[str, Any],
        mjc_actuator_ctrl_source_list: list[int],
        mjc_actuator_to_newton_idx_list: list[int],
        mjc_actuator_to_target_q_idx_list: list[int],
        mjc_actuator_to_target_q_axis_idx_list: list[int],
        mjc_actuator_to_newton_ball_jnt_list: list[int],
        dof_to_mjc_joint: np.ndarray,
        mjc_joint_names: list[str],
        selected_tendons: list[int],
        mjc_tendon_names: list[str],
        body_name_mapping: dict[int, str],
        site_mapping: dict[int, str] | None = None,
    ) -> int:
        """Initialize MuJoCo general actuators from custom attributes.

        Only processes CTRL_DIRECT actuators (motor, general, etc.) from the
        mujoco:actuator custom attributes. JOINT_TARGET actuators (position/velocity)
        are handled separately in the joint iteration loop.

        For CTRL_DIRECT actuators targeting joints, this method uses the DOF index
        stored in actuator_trnid (see import_mjcf.py) to look up the correct MuJoCo
        joint name. This is necessary because Newton may combine multiple MJCF joints
        into one, but MuJoCo needs the specific joint name (e.g., "joint_ang1" not "joint").

        Args:
            model: The Newton model.
            spec: The MuJoCo spec to add actuators to.
            template_world: The world index to use as the template.
            actuator_args: Default actuator arguments.
            mjc_actuator_ctrl_source_list: List to append control sources to.
            mjc_actuator_to_newton_idx_list: List to append Newton indices to.
            dof_to_mjc_joint: Mapping from Newton DOF index to MuJoCo joint index.
                Used to resolve CTRL_DIRECT joint actuators to their MuJoCo targets.
            mjc_joint_names: List of MuJoCo joint names indexed by MuJoCo joint index.
                Used together with dof_to_mjc_joint to get the correct joint name.
            body_name_mapping: Mapping from Newton body index to de-duplicated MuJoCo body name.
            site_mapping: Mapping from Newton shape index (sites) to MuJoCo site name.
                Used to resolve CTRL_DIRECT actuators targeting sites.
        Returns:
            int: Number of actuators added.
        """
        if site_mapping is None:
            site_mapping = {}
        mujoco = self._mujoco

        mujoco_attrs = getattr(model, "mujoco", None)
        mujoco_actuator_count = model.custom_frequency_counts.get("mujoco:actuator", 0)

        if mujoco_actuator_count == 0 or mujoco_attrs is None or not hasattr(mujoco_attrs, "actuator_trnid"):
            return 0

        actuator_count = 0

        # actuator_trnid[:,0] is the target index, actuator_trntype determines its meaning
        actuator_trnid = mujoco_attrs.actuator_trnid.numpy()
        trntype_arr = mujoco_attrs.actuator_trntype.numpy() if hasattr(mujoco_attrs, "actuator_trntype") else None
        ctrl_source_arr = mujoco_attrs.ctrl_source.numpy() if hasattr(mujoco_attrs, "ctrl_source") else None
        ctrl_type_arr = mujoco_attrs.ctrl_type.numpy() if hasattr(mujoco_attrs, "ctrl_type") else None
        actuator_world_arr = mujoco_attrs.actuator_world.numpy() if hasattr(mujoco_attrs, "actuator_world") else None
        actuator_target_label_arr = getattr(mujoco_attrs, "actuator_target_label", None)
        actuator_label_arr = getattr(mujoco_attrs, "actuator_label", None)
        joint_dof_label_arr = getattr(mujoco_attrs, "joint_dof_label", None)
        tendon_label_arr = getattr(mujoco_attrs, "tendon_label", None)
        used_actuator_names: set[str] = {a.name for a in spec.actuators if a.name}

        # Build reverse lookup from shape label (prim path) to site name
        # so we can resolve actuator target labels that reference sites.
        site_label_to_name: dict[str, str] = {}
        for shape_idx, site_name in site_mapping.items():
            if shape_idx < len(model.shape_label):
                site_label_to_name[model.shape_label[shape_idx]] = site_name

        def resolve_target_from_label(target_label: str) -> tuple[int, int]:
            if isinstance(joint_dof_label_arr, list):
                try:
                    return int(SolverMuJoCo.TrnType.JOINT), joint_dof_label_arr.index(target_label)
                except ValueError:
                    pass
            if isinstance(tendon_label_arr, list):
                try:
                    return int(SolverMuJoCo.TrnType.TENDON), tendon_label_arr.index(target_label)
                except ValueError:
                    pass
            # Check if the target label matches a site shape label.
            # For site targets, return trntype=SITE with target_idx=0
            # (the actual site name is resolved in the SITE branch below).
            if target_label in site_label_to_name:
                return int(SolverMuJoCo.TrnType.SITE), 0
            return -1, -1

        # Pre-fetch range/limited arrays to avoid per-element .numpy() calls
        has_ctrlrange_arr = (
            mujoco_attrs.actuator_has_ctrlrange.numpy() if hasattr(mujoco_attrs, "actuator_has_ctrlrange") else None
        )
        ctrlrange_arr = mujoco_attrs.actuator_ctrlrange.numpy() if hasattr(mujoco_attrs, "actuator_ctrlrange") else None
        ctrllimited_arr = (
            mujoco_attrs.actuator_ctrllimited.numpy() if hasattr(mujoco_attrs, "actuator_ctrllimited") else None
        )
        has_forcerange_arr = (
            mujoco_attrs.actuator_has_forcerange.numpy() if hasattr(mujoco_attrs, "actuator_has_forcerange") else None
        )
        forcerange_arr = (
            mujoco_attrs.actuator_forcerange.numpy() if hasattr(mujoco_attrs, "actuator_forcerange") else None
        )
        forcelimited_arr = (
            mujoco_attrs.actuator_forcelimited.numpy() if hasattr(mujoco_attrs, "actuator_forcelimited") else None
        )
        has_actrange_arr = (
            mujoco_attrs.actuator_has_actrange.numpy() if hasattr(mujoco_attrs, "actuator_has_actrange") else None
        )
        actrange_arr = mujoco_attrs.actuator_actrange.numpy() if hasattr(mujoco_attrs, "actuator_actrange") else None
        actlimited_arr = (
            mujoco_attrs.actuator_actlimited.numpy() if hasattr(mujoco_attrs, "actuator_actlimited") else None
        )
        ctrlspec_arr = mujoco_attrs.actuator_ctrlspec.numpy() if hasattr(mujoco_attrs, "actuator_ctrlspec") else None
        damping_arr = mujoco_attrs.actuator_damping.numpy() if hasattr(mujoco_attrs, "actuator_damping") else None
        dampingpoly_arr = (
            mujoco_attrs.actuator_dampingpoly.numpy() if hasattr(mujoco_attrs, "actuator_dampingpoly") else None
        )
        armature_arr = mujoco_attrs.actuator_armature.numpy() if hasattr(mujoco_attrs, "actuator_armature") else None
        lengthrange_arr = (
            mujoco_attrs.actuator_lengthrange.numpy() if hasattr(mujoco_attrs, "actuator_lengthrange") else None
        )
        for mujoco_act_idx in range(mujoco_actuator_count):
            # Skip JOINT_TARGET actuators - they're already added via joint_target_mode path
            if ctrl_source_arr is not None:
                ctrl_source = int(ctrl_source_arr[mujoco_act_idx])
                if ctrl_source == SolverMuJoCo.CtrlSource.JOINT_TARGET:
                    continue  # Already handled in joint iteration

            # Only include actuators from the first world (template) or global actuators
            if actuator_world_arr is not None:
                actuator_world = int(actuator_world_arr[mujoco_act_idx])
                if actuator_world != template_world and actuator_world != -1:
                    continue  # Skip actuators from other worlds

            target_idx = int(actuator_trnid[mujoco_act_idx, 0])
            target_idx_alt = int(actuator_trnid[mujoco_act_idx, 1])
            slider_site_name = None
            refsite_name = None

            # Determine target type from trntype enum (JOINT, TENDON, SITE, BODY, ...).
            trntype = int(trntype_arr[mujoco_act_idx]) if trntype_arr is not None else 0
            target_label = ""
            if isinstance(actuator_target_label_arr, list) and mujoco_act_idx < len(actuator_target_label_arr):
                target_label = actuator_target_label_arr[mujoco_act_idx]

            # Backward compatibility for older USD parsing that wrote tendon index to trnid[1].
            if trntype == int(SolverMuJoCo.TrnType.TENDON):
                if target_idx < 0 and target_idx_alt >= 0:
                    target_idx = target_idx_alt
                elif target_idx == 0 and target_idx_alt > 0:
                    target_idx = target_idx_alt

            # Deferred target resolution: when USD parsing ran before tendon rows were available,
            # keep actuator_target_label and resolve the final (type, index) here.
            if target_idx < 0 and target_label:
                resolved_type, resolved_idx = resolve_target_from_label(target_label)
                if resolved_idx >= 0:
                    trntype = resolved_type
                    target_idx = resolved_idx
            if target_idx < 0:
                warnings.warn(
                    f"MuJoCo actuator {mujoco_act_idx} has unresolved target '{target_label}'. Skipping actuator.",
                    NewtonWarning,
                    stacklevel=2,
                )
                continue

            if trntype in (
                int(SolverMuJoCo.TrnType.JOINT),
                int(SolverMuJoCo.TrnType.JOINT_IN_PARENT),
            ):
                # For CTRL_DIRECT joint actuators, actuator_trnid stores a DOF index
                # (not a Newton joint index). This allows us to find the specific MuJoCo
                # joint when Newton has combined multiple MJCF joints into one.
                dof_idx = target_idx
                dofs_per_world = len(dof_to_mjc_joint)
                if dof_idx < 0 or dof_idx >= dofs_per_world:
                    if wp.config.log_level <= wp.LOG_DEBUG:
                        logger.warning("MuJoCo actuator %s has invalid DOF target %s", mujoco_act_idx, dof_idx)
                    continue
                mjc_joint_idx = dof_to_mjc_joint[dof_idx]
                if mjc_joint_idx < 0 or mjc_joint_idx >= len(mjc_joint_names):
                    if wp.config.log_level <= wp.LOG_DEBUG:
                        logger.warning("MuJoCo actuator %s DOF %s not mapped to MuJoCo joint", mujoco_act_idx, dof_idx)
                    continue
                target_name = mjc_joint_names[mjc_joint_idx]
            elif trntype == int(SolverMuJoCo.TrnType.TENDON):
                try:
                    mjc_tendon_idx = selected_tendons.index(target_idx)
                    target_name = mjc_tendon_names[mjc_tendon_idx]
                except (ValueError, IndexError):
                    if wp.config.log_level <= wp.LOG_DEBUG:
                        logger.warning(
                            "MuJoCo actuator %s references tendon %s not in MuJoCo", mujoco_act_idx, target_idx
                        )
                    continue
            elif trntype == int(SolverMuJoCo.TrnType.BODY):
                if target_idx < 0 or target_idx >= len(model.body_label):
                    if wp.config.log_level <= wp.LOG_DEBUG:
                        logger.warning("MuJoCo actuator %s has invalid body target %s", mujoco_act_idx, target_idx)
                    continue
                target_name = body_name_mapping.get(target_idx)
                if target_name is None:
                    if wp.config.log_level <= wp.LOG_DEBUG:
                        logger.warning(
                            "MuJoCo actuator %s references body %s not present in the MuJoCo export.",
                            mujoco_act_idx,
                            target_idx,
                        )
                    continue
            elif trntype == int(SolverMuJoCo.TrnType.SITE):
                # Resolve site target: prefer label when available (USD path),
                # then fall back to index-based lookup (MJCF/direct trnid path).
                # Label-first avoids sentinel target_idx=0 colliding with a real site.
                site_name = None
                if target_label:
                    site_name = site_label_to_name.get(target_label)
                if site_name is None:
                    site_name = site_mapping.get(target_idx)
                if site_name is None:
                    if wp.config.log_level <= wp.LOG_DEBUG:
                        logger.warning(
                            "MuJoCo actuator %s site target '%s' not found in site mapping",
                            mujoco_act_idx,
                            target_label,
                        )
                    continue
                target_name = site_name
                if target_idx_alt >= 0:
                    refsite_name = site_mapping.get(target_idx_alt)
                    if refsite_name is None:
                        if wp.config.log_level <= wp.LOG_DEBUG:
                            logger.warning(
                                "MuJoCo actuator %s references site %s as refsite, but it is not present in the "
                                "MuJoCo export.",
                                mujoco_act_idx,
                                target_idx_alt,
                            )
                        continue
            elif trntype == int(SolverMuJoCo.TrnType.SLIDERCRANK):
                target_name = site_mapping.get(target_idx)
                slider_site_name = site_mapping.get(target_idx_alt)
                if target_name is None or slider_site_name is None:
                    if wp.config.log_level <= wp.LOG_DEBUG:
                        logger.warning(
                            "MuJoCo slider-crank actuator %s references unavailable sites %s, %s",
                            mujoco_act_idx,
                            target_idx,
                            target_idx_alt,
                        )
                    continue
            else:
                # TODO: Support remaining MuJoCo transmission types.
                if wp.config.log_level <= wp.LOG_DEBUG:
                    logger.warning("MuJoCo actuator %s has unsupported trntype %s", mujoco_act_idx, trntype)
                continue

            general_args = dict(actuator_args)
            if slider_site_name is not None:
                general_args["slidersite"] = slider_site_name

            # Get custom attributes for this MuJoCo actuator
            if hasattr(mujoco_attrs, "actuator_gainprm"):
                gainprm = mujoco_attrs.actuator_gainprm.numpy()[mujoco_act_idx]
                general_args["gainprm"] = list(gainprm)  # All 10 elements
            if hasattr(mujoco_attrs, "actuator_biasprm"):
                biasprm = mujoco_attrs.actuator_biasprm.numpy()[mujoco_act_idx]
                general_args["biasprm"] = list(biasprm)  # All 10 elements
            if hasattr(mujoco_attrs, "actuator_dynprm"):
                dynprm = mujoco_attrs.actuator_dynprm.numpy()[mujoco_act_idx]
                general_args["dynprm"] = list(dynprm)  # All 10 elements
            if hasattr(mujoco_attrs, "actuator_gear"):
                gear_arr = mujoco_attrs.actuator_gear.numpy()[mujoco_act_idx]
                general_args["gear"] = list(gear_arr)
            if hasattr(mujoco_attrs, "actuator_cranklength"):
                cranklength = float(mujoco_attrs.actuator_cranklength.numpy()[mujoco_act_idx])
                general_args["cranklength"] = cranklength
            if damping_arr is not None or dampingpoly_arr is not None:
                damping = float(damping_arr[mujoco_act_idx]) if damping_arr is not None else 0.0
                dampingpoly = dampingpoly_arr[mujoco_act_idx] if dampingpoly_arr is not None else (0.0, 0.0)
                general_args["damping"] = [damping, *dampingpoly]
            if armature_arr is not None:
                general_args["armature"] = float(armature_arr[mujoco_act_idx])
            # Pass authored or natively resolved ranges (has_*range flags), then
            # let MuJoCo resolve auto-limited flags via spec.compiler.autolimits.
            if has_ctrlrange_arr is not None and has_ctrlrange_arr[mujoco_act_idx]:
                general_args["ctrlrange"] = tuple(ctrlrange_arr[mujoco_act_idx])
            if ctrllimited_arr is not None:
                general_args["ctrllimited"] = int(ctrllimited_arr[mujoco_act_idx])
            if has_forcerange_arr is not None and has_forcerange_arr[mujoco_act_idx]:
                general_args["forcerange"] = tuple(forcerange_arr[mujoco_act_idx])
            if forcelimited_arr is not None:
                general_args["forcelimited"] = int(forcelimited_arr[mujoco_act_idx])
            if has_actrange_arr is not None and has_actrange_arr[mujoco_act_idx]:
                general_args["actrange"] = tuple(actrange_arr[mujoco_act_idx])
            if actlimited_arr is not None:
                general_args["actlimited"] = int(actlimited_arr[mujoco_act_idx])
            if lengthrange_arr is not None:
                # MuJoCo keeps a valid authored range and only computes (0, 0) ranges for muscles.
                general_args["lengthrange"] = tuple(lengthrange_arr[mujoco_act_idx])
            if hasattr(mujoco_attrs, "actuator_actearly"):
                actearly = mujoco_attrs.actuator_actearly.numpy()[mujoco_act_idx]
                general_args["actearly"] = bool(actearly)
            if hasattr(mujoco_attrs, "actuator_actdim"):
                actdim = mujoco_attrs.actuator_actdim.numpy()[mujoco_act_idx]
                if actdim >= 0:  # -1 means auto
                    general_args["actdim"] = int(actdim)
            if ctrlspec_arr is not None and ctrlspec_arr[mujoco_act_idx] != 0:
                general_args["ctrlspec"] = int(ctrlspec_arr[mujoco_act_idx])
            if hasattr(mujoco_attrs, "actuator_dyntype"):
                dyntype = int(mujoco_attrs.actuator_dyntype.numpy()[mujoco_act_idx])
                general_args["dyntype"] = dyntype
            if hasattr(mujoco_attrs, "actuator_gaintype"):
                gaintype = int(mujoco_attrs.actuator_gaintype.numpy()[mujoco_act_idx])
                general_args["gaintype"] = gaintype
            if hasattr(mujoco_attrs, "actuator_biastype"):
                biastype = int(mujoco_attrs.actuator_biastype.numpy()[mujoco_act_idx])
                general_args["biastype"] = biastype
            ctrl_type = int(ctrl_type_arr[mujoco_act_idx]) if ctrl_type_arr is not None else -1
            ctrlspec = int(ctrlspec_arr[mujoco_act_idx]) if ctrlspec_arr is not None else 0
            is_dcmotor = ctrl_type == int(SolverMuJoCo.CtrlType.DCMOTOR) or general_args.get("gaintype") == int(
                mujoco.mjtGain.mjGAIN_DCMOTOR
            )
            if is_dcmotor and ctrlspec != 0:  # Zero leaves input inference to MuJoCo.
                dcmotor.parse_input(ctrlspec)
            # Map trntype integer to MuJoCo enum and override default in general_args
            trntype_enum = {
                int(SolverMuJoCo.TrnType.JOINT): mujoco.mjtTrn.mjTRN_JOINT,
                int(SolverMuJoCo.TrnType.JOINT_IN_PARENT): mujoco.mjtTrn.mjTRN_JOINTINPARENT,
                int(SolverMuJoCo.TrnType.TENDON): mujoco.mjtTrn.mjTRN_TENDON,
                int(SolverMuJoCo.TrnType.SITE): mujoco.mjtTrn.mjTRN_SITE,
                int(SolverMuJoCo.TrnType.BODY): mujoco.mjtTrn.mjTRN_BODY,
                int(SolverMuJoCo.TrnType.SLIDERCRANK): mujoco.mjtTrn.mjTRN_SLIDERCRANK,
            }.get(trntype, mujoco.mjtTrn.mjTRN_JOINT)
            general_args["trntype"] = trntype_enum
            if refsite_name is not None:
                general_args["refsite"] = refsite_name
            # The MuJoCo compiler resolves a positive biasprm[2] as dampratio on position-like general actuators.
            act = spec.add_actuator(target=target_name, **general_args)
            actuator_label = ""
            if isinstance(actuator_label_arr, list) and mujoco_act_idx < len(actuator_label_arr):
                actuator_label = str(actuator_label_arr[mujoco_act_idx]).strip()
            if actuator_label:
                act.name = _unique_name(actuator_label, used_actuator_names)
            # CTRL_DIRECT actuators - store MJCF-order index into control.mujoco.ctrl
            # mujoco_act_idx is the index in Newton's mujoco:actuator frequency (MJCF order)
            mjc_actuator_ctrl_source_list.append(1)  # CTRL_DIRECT
            mjc_actuator_to_newton_idx_list.append(mujoco_act_idx)
            mjc_actuator_to_target_q_idx_list.append(-1)
            mjc_actuator_to_target_q_axis_idx_list.append(-1)
            mjc_actuator_to_newton_ball_jnt_list.append(-1)
            actuator_count += 1

        return actuator_count

    def __init__(
        self,
        model: Model,
        *,
        separate_worlds: bool | None = None,
        njmax: int | None = None,
        njmax_nnz: int | None = None,
        nconmax: int | None = None,
        iterations: int | None = None,
        ls_iterations: int | None = None,
        ccd_iterations: int | None = None,
        sdf_iterations: int | None = None,
        sdf_initpoints: int | None = None,
        noslip_iterations: int | None = None,
        noslip_tolerance: float | None = None,
        solver: int | str | None = None,
        integrator: int | str | None = None,
        cone: int | str | None = None,
        jacobian: int | str | None = None,
        impratio: float | None = None,
        tolerance: float | None = None,
        ls_tolerance: float | None = None,
        ccd_tolerance: float | None = None,
        density: float | None = None,
        viscosity: float | None = None,
        wind: tuple | None = None,
        magnetic: tuple | None = None,
        use_mujoco_cpu: bool = False,
        enable_multiccd: bool | None = None,
        enable_sleeping: bool | None = None,
        nvmax: int | None = None,
        sleep_tolerance: float | None = None,
        disable_contacts: bool | None = None,
        disable_sensors: bool | None = None,
        update_data_interval: int | None = None,
        save_to_mjcf: str | None = None,
        use_mujoco_contacts: bool = True,
        use_speculative_contacts: bool = False,
        include_sites: bool = True,
        skip_visual_only_geoms: bool = True,
        deterministic: wp.DeterministicMode | None = None,
        strict_capacity: bool = False,
        kinematic_switchable_roots: bool = True,
        kinematic_root_mode: Literal["weld", "mocap"] | None = None,
        run_qacc_smooth: bool = False,
    ):
        """
        Solver options (e.g., ``impratio``) follow this resolution priority:

        1. **Constructor argument** - If provided, same value is used for all worlds.
        2. **Newton model custom attribute** (``model.mujoco.<option>``) - Supports per-world values.
        3. **MuJoCo default** - Used if neither of the above is set.

        For imported MJCF position drives using joint-target control and ``dampratio``,
        construction writes resolved damping into zero entries of ``model.joint_target_kd``
        and consumes the placeholders in ``model.mujoco.actuator_biasprm``. These coefficients
        use the initial physical inertia, armature, and position gain; later inertia edits
        or solver reconstruction do not recompute them. Update ``joint_target_kd`` explicitly
        to change damping. Other consumers of the same model see the initialized values.
        Direct actuators keep their ``dampratio`` (a positive ``biasprm[2]``), which is resolved
        from each world's current physical inertia and position gain whenever model changes
        refresh MuJoCo's constants.
        ``use_mujoco_cpu=True`` supports single-world models only.

        Args:
            model: The model to be simulated.
            separate_worlds: If True, each Newton world is mapped to a separate MuJoCo world; with
                ``use_mujoco_cpu=True``, only the first world is simulated. If None, each world of a
                multi-world model is mapped to its own MuJoCo world.

                .. deprecated:: 1.9
                    Passing any value is deprecated; the mapping will always follow the model's world count.
            njmax: Maximum number of constraints per world. If None, a default
                value is estimated automatically from the initial constraints and
                the per-world contact capacity (``nconmax``), so raising
                ``nconmax`` also raises the default. An explicit value is preserved
                unless it cannot hold the initial MuJoCo constraints; in that case,
                it is increased with a warning.
            njmax_nnz: Sparse constraint Jacobian nonzero capacity per world. If provided, must be non-negative and large enough for the initial sparse Jacobian. If None, derived from the model's constraint counts and njmax, plus friction nonzeros for every DOF and tendon.
            nconmax: Number of contact points per world. If None, a default value
                is estimated automatically. An explicit value is preserved unless
                it cannot hold the initial MuJoCo contacts; in that case, it is
                increased with a warning. With ``use_mujoco_cpu=True``, this limits contact
                export rather than simulation; excess runtime contacts are omitted
                from the export with a warning.
            iterations: Number of solver iterations. If None, uses model custom attribute or MuJoCo's default (100).
            ls_iterations: Number of line search iterations for the solver. If None, uses model custom attribute or MuJoCo's default (50).
            ccd_iterations: Maximum CCD iterations. If None, uses model custom attribute or MuJoCo's default (35).
            sdf_iterations: Maximum surface-polish iterations per SDF contact candidate (MuJoCo caps it at 3; 0 skips polishing). If None, uses model custom attribute or MuJoCo's default (10).
            sdf_initpoints: Ignored.

                .. deprecated:: 1.10
                    Passing any value is deprecated; MuJoCo 4.2 ignores ``sdf_initpoints``.
            noslip_iterations: Maximum noslip solver iterations; 0 disables the noslip solver. If None, uses model custom attribute or MuJoCo's default (0).
            noslip_tolerance: Noslip solver tolerance for early termination. If None, uses model custom attribute or MuJoCo's default (1e-6).
            solver: Solver type. Can be "cg" or "newton", or their corresponding MuJoCo integer constants. If None, uses model custom attribute or Newton's default ("newton").
            integrator: Integrator type. Can be "euler", "rk4", "implicit", "implicitfast", or "discrete", or their corresponding MuJoCo integer constants. If None, uses model custom attribute or Newton's default ("implicitfast").
            cone: The type of contact friction cone. Can be "pyramidal", "elliptic", or their corresponding MuJoCo integer constants. If None, uses model custom attribute or Newton's default ("pyramidal").
            jacobian: Jacobian computation method. Can be "dense", "sparse", or "auto", or their corresponding MuJoCo integer constants. If None, uses model custom attribute or MuJoCo's default ("auto").
            impratio: Frictional-to-normal constraint impedance ratio. If None, uses model custom attribute or MuJoCo's default (1.0).
            tolerance: Solver tolerance for early termination. If None, uses model custom attribute or MuJoCo's default (1e-8).
            ls_tolerance: Line search tolerance for early termination. If None, uses model custom attribute or MuJoCo's default (0.01).
            ccd_tolerance: Continuous collision detection tolerance. If None, uses model custom attribute or MuJoCo's default (1e-6).
            density: Medium density for lift and drag forces. If None, uses model custom attribute or MuJoCo's default (0.0).
            viscosity: Medium viscosity for lift and drag forces. If None, uses model custom attribute or MuJoCo's default (0.0).
            wind: Wind velocity vector (x, y, z) for lift and drag forces. If None, uses model custom attribute or MuJoCo's default (0, 0, 0).
            magnetic: Global magnetic flux vector (x, y, z). If None, uses model custom attribute or MuJoCo's default (0, -0.5, 0).
            use_mujoco_cpu: If True, use MuJoCo's C implementation instead of `mujoco_warp`.
            enable_multiccd: If True, enable multi-CCD contact generation (up to 4 contact points per geom pair instead of 1). If False, disable it. If None, use the model custom attribute or disable it by default.
            enable_sleeping: Whether to enable MuJoCo Warp's sleeping optimization. If None, uses the model custom attribute or defaults to False. Sleeping requires the GPU backend, the Newton solver, MuJoCo contact handling, island detection, and a non-RK4 integrator.
            nvmax: Ignored.

                .. deprecated:: 1.10
                    Passing any value is deprecated; MuJoCo Warp solves only the awake islands of sleeping worlds.
            sleep_tolerance: Sleep velocity tolerance. If None, uses model custom attribute or MuJoCo default (0.001).
            disable_contacts: If True, disable contact computation in MuJoCo. If False, enable it. If None, use the model custom attribute or enable it by default.
            disable_sensors: If True, disable sensor computation in MuJoCo. If False, enable it. If None, use the model custom attribute or enable it by default. ``body_qdd`` and ``body_parent_f`` are still computed on either backend when requested through solver observables.
            update_data_interval: Frequency (in simulation steps) at which to update the MuJoCo Data object from the Newton state. If 0, Data is never updated after initialization. If None, Data is updated on every step.

                .. deprecated:: 1.8
                    Passing any value is deprecated; Data will always be updated on every step.
            save_to_mjcf: Optional path to save the generated MJCF model file.
            use_mujoco_contacts: If True, use MuJoCo collision detection. If False, use Newton-generated contacts
                supplied to :meth:`step`. Must be True with ``use_mujoco_cpu=True``.
                Newton heightfield contacts limit the per-contact penetration recovery target to 1 m/s
                by reducing normal stiffness when needed relative to contact damping.
            use_speculative_contacts: Add frictionless normal constraints for separated Newton
                contact candidates, bounding closing velocity by clearance divided by the physics timestep.
                Requires ``use_mujoco_contacts=False``, the MuJoCo Warp backend, and Euler or implicitfast
                integration. Enable velocity expansion in :class:`newton.CollisionPipeline` and pass its
                contacts to :meth:`step`. This mitigates tunneling; it is not continuous collision detection
                and does not make penetrating contacts rigid.

                .. experimental::

                    The ``use_speculative_contacts=True`` mode may change without prior notice.
            include_sites: If ``True`` (default), Newton shapes marked with ``ShapeFlags.SITE`` are exported as MuJoCo sites. Sites are non-colliding reference points used for sensor attachment, debugging, or as frames of reference. If ``False``, sites are skipped during export. Defaults to ``True``.
            skip_visual_only_geoms: If ``True`` (default), geometries used only for visualization (i.e. not involved in collision) are excluded from the exported MuJoCo spec. This avoids mismatches with models that use explicit ``<contact>`` definitions for collision geometry.
            deterministic: Deterministic mode for MuJoCo Warp solver kernels. Pass a
                :class:`warp.DeterministicMode`, or ``None`` to inherit
                ``wp.config.deterministic``. MuJoCo Warp native determinism
                flags map ``RUN_TO_RUN`` to ``DeterminismType.ALL`` before
                model-constant initialization. This requests the backend's
                available deterministic operations, not an end-to-end guarantee.
                ``ALL`` includes MuJoCo Warp's canonical contact and constraint
                row ordering, which also orders contacts converted from Newton.
                With Newton contacts, separately enable deterministic ordering on
                :class:`newton.CollisionPipeline`. Neither setting guarantees
                bitwise equality across devices, batch sizes, or backend versions.
                Native backends reject modes stronger than ``RUN_TO_RUN``.
                Deterministic stepping is much slower and can exhaust device
                memory for large models with many worlds; see
                :ref:`mujoco-determinism` for its cost and downstream limitations.
            strict_capacity: If ``True``, raise a ``RuntimeError`` when the
                Newton contact pipeline buffer *capacity*
                (``contacts.rigid_contact_max``) exceeds MuJoCo Warp's buffer
                *capacity* (``nconmax``); the check runs at the start of every
                step and requires no GPU sync.  This is a capacity mismatch,
                not evidence that contacts were actually dropped — the two
                buffers are sized by independent heuristics and routinely
                disagree even on scenes that never overflow — so it is not
                reported by default (``False``).  Runtime overflow (contacts
                actually dropped during a step) is always reported GPU-side
                via a ``wp.printf`` message; to detect it in Python without a
                GPU sync, request ``ObservableKind.OVERFLOW`` via
                :meth:`observables` and check the bitmask after each step.
            kinematic_switchable_roots: If ``True``, every movable root gets an inactive
                weld so it can be switched to kinematic at runtime. If ``False``, only roots
                that are kinematic in some world at construction get one, which keeps the
                compiled MuJoCo model free of unused welds. Roots exported as mocap bodies
                have no weld and stay kinematic.
            kinematic_root_mode: How kinematic roots that are not fixed to the world are exported.

                - ``"weld"`` (used when omitted): a kinematic root keeps its MuJoCo degrees of freedom and a
                  weld holds it, so it can become dynamic at runtime and everything attached to it
                  sees its velocity. A root without mass or inertia is a MuJoCo mocap body instead,
                  whose velocity MuJoCo does not see.
                - ``"mocap"``: a root that is kinematic in every world when the solver is created is a
                  MuJoCo mocap body whatever its mass. It adds no degrees of freedom or constraint
                  rows and cannot become dynamic at runtime, and a joint target or joint actuator on
                  it is not created. Contact friction sees the velocity of every kinematic mocap
                  root; the contact normal does not, so a root that moves into a body pushes it
                  through penetration only. This suits roots that are re-posed and otherwise rest,
                  and surfaces that move along themselves. A root with mass keeps the weld if it has
                  movable joints below it, if a loop joint, equality constraint, mimic relationship,
                  tendon or relative site actuator involves it, or if its joint has an imported
                  ``springdamper``. See :ref:`mujoco-kinematic-root-mode`.

                .. deprecated:: 1.10
                    Omitting the argument is deprecated for a model with kinematic roots that
                    ``"mocap"`` changes: roots with mass, which it exports without a weld, so they push
                    or lift bodies only by penetrating them, cannot be switched to dynamic at runtime,
                    and lose joint targets and joint actuators on their joint, and, unless contacts are
                    disabled, massless roots with colliding shapes, whose contacts it gives the root's
                    velocity. The default will change to ``"mocap"``; pass ``"weld"`` to keep the
                    current behavior, which roots that push or lift, such as moving platforms, need.
                    See :ref:`mujoco-kinematic-root-mode`.
            run_qacc_smooth: If ``False`` (default), MuJoCo Warp starts its Newton solver from the
                previous step's acceleration and skips the unconstrained acceleration ``qacc_smooth``
                and the factorization of the inertia matrix, which makes the step faster. Both are
                then stale after a step: pass ``True`` to read ``mjw_data.qacc_smooth`` or to request
                :attr:`ObservableKind.QACC_SMOOTH`, and call ``mujoco_warp.factor_m`` before
                ``mujoco_warp.solve_m``. MuJoCo Warp computes both
                regardless with the CG solver, noslip iterations, warmstart disabled, no solver
                iterations, or ``njmax=0``, and so does native MuJoCo (``use_mujoco_cpu=True``), except that it
                may zero ``qacc_smooth`` on constrained steps with ``integrator="discrete"``.

        """
        if update_data_interval is not None:
            warnings.warn(_UPDATE_DATA_INTERVAL_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
        if nvmax is not None:
            warnings.warn(_NVMAX_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
        if sdf_initpoints is not None:
            warnings.warn(_SDF_INITPOINTS_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
        if separate_worlds is not None:
            warnings.warn(_SEPARATE_WORLDS_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
        super().__init__(model)
        self._raise_if_kinematic_particles()
        self._kinematic_switchable_roots = kinematic_switchable_roots
        if kinematic_root_mode not in (None, "weld", "mocap"):
            raise ValueError(f"kinematic_root_mode must be 'weld' or 'mocap', got {kinematic_root_mode!r}.")
        self._kinematic_root_mode = kinematic_root_mode or "weld"
        self._kinematic_root_mode_omitted = kinematic_root_mode is None
        self._mocap_default_welded_roots = 0
        self._mocap_default_mocap_roots = 0
        if use_speculative_contacts and use_mujoco_contacts:
            raise ValueError("use_speculative_contacts=True requires Newton contacts on the MuJoCo Warp backend.")
        self._use_speculative_contacts = use_speculative_contacts

        # Import and cache MuJoCo modules (only happens once per class)
        mujoco, _ = self.import_mujoco()
        mujoco_attrs = getattr(model, "mujoco", None)
        if enable_sleeping is None:
            if mujoco_attrs is not None and hasattr(mujoco_attrs, "enable_sleeping"):
                enable_sleeping = bool(mujoco_attrs.enable_sleeping.numpy()[0])
            else:
                enable_sleeping = False
        elif not isinstance(enable_sleeping, bool | np.bool_):
            raise TypeError(f"enable_sleeping must be a bool or None, got {type(enable_sleeping).__name__}.")
        enable_sleeping = bool(enable_sleeping)
        if enable_sleeping and use_mujoco_cpu:
            raise ValueError("enable_sleeping=True requires the MuJoCo Warp GPU backend (use_mujoco_cpu=False).")
        if enable_sleeping and not use_mujoco_contacts:
            raise ValueError(
                "enable_sleeping=True requires use_mujoco_contacts=True so contacts can wake sleeping bodies."
            )
        if njmax_nnz is not None:
            if isinstance(njmax_nnz, bool) or not isinstance(njmax_nnz, int | np.integer):
                raise TypeError(f"njmax_nnz must be an integer or None, got {type(njmax_nnz).__name__}.")
            if njmax_nnz < 0:
                raise ValueError(f"njmax_nnz must be non-negative, got {njmax_nnz}.")
            njmax_nnz = int(njmax_nnz)
        if sleep_tolerance is not None and (not math.isfinite(sleep_tolerance) or sleep_tolerance < 0.0):
            raise ValueError(f"sleep_tolerance must be finite and non-negative, got {sleep_tolerance}.")
        self.enable_sleeping = enable_sleeping
        """Whether MuJoCo Warp sleeping is enabled."""
        self._nvmax = nvmax
        self._sleep_awake_value = -(1 + int(mujoco.mjMINAWAKE))
        self._sleep_qpos: wp.array2d[wp.float32] | None = None
        self._sleep_qpos_treeid: wp.array[wp.int32] | None = None
        self._sleep_tree_changed: wp.array2d[wp.int32] | None = None
        self._initial_tree_asleep: wp.array[wp.int32] | None = None
        self._initial_tree_awake: wp.array[wp.int32] | None = None
        self._initial_body_awake: wp.array[wp.int32] | None = None
        self._initial_body_awake_ind: wp.array[wp.int32] | None = None
        self._initial_dof_awake_ind: wp.array[wp.int32] | None = None
        self._initial_ntree_awake = 0
        self._initial_nbody_awake = 0
        self._initial_nv_awake = 0
        self._initial_model_sync = True
        self._deterministic = deterministic if deterministic is not None else wp.config.deterministic
        self._strict_capacity = strict_capacity
        if not use_mujoco_cpu and self._deterministic not in (
            wp.DeterministicMode.NOT_GUARANTEED,
            wp.DeterministicMode.RUN_TO_RUN,
        ):
            raise ValueError(
                "Native MuJoCo Warp determinism supports only NOT_GUARANTEED and RUN_TO_RUN, "
                f"got {self._deterministic!r} "
                f"from {'wp.config.deterministic' if deterministic is None else 'deterministic'}; "
                "pass deterministic=wp.DeterministicMode.RUN_TO_RUN or NOT_GUARANTEED to override"
            )
        if not use_mujoco_cpu:
            # MJWarp's step pipeline spans several modules (forward dynamics,
            # smooth dynamics, constraints, solver, and optional collision).
            # Newton-to-MJWarp contact conversion also belongs to this solver
            # path and compacts contacts with atomics. Keep the resolved mode
            # as the single source of truth instead of relying on global Warp
            # determinism during module import.
            self._set_mujoco_warp_module_options()

        # Deferred from module scope: wp.static() in this kernel imports mujoco_warp.
        if SolverMuJoCo._convert_mjw_contacts_to_newton_kernel is None:
            SolverMuJoCo._convert_mjw_contacts_to_newton_kernel = create_convert_mjw_contacts_to_newton_kernel()

        # --- New unified mappings: MuJoCo[world, entity] -> Newton[entity] ---
        self.mjc_body_to_newton: wp.array2d[wp.int32] | None = None
        """Mapping from MuJoCo [world, body] to Newton body index. Shape [nworld, nbody], dtype int32."""
        self.mjc_geom_to_newton_shape: wp.array2d[wp.int32] | None = None
        """Mapping from MuJoCo [world, geom] to Newton shape index. Shape [nworld, ngeom], dtype int32."""
        self.mjc_site_to_newton_shape: wp.array2d[wp.int32] | None = None
        """Mapping from MuJoCo [world, site] to Newton shape index. Shape [nworld, nsite], dtype int32.

        Entries are ``-1`` for MuJoCo sites that have no corresponding Newton shape."""
        self.mjc_jnt_to_newton_jnt: wp.array2d[wp.int32] | None = None
        """Mapping from MuJoCo [world, joint] to Newton joint index. Shape [nworld, njnt], dtype int32."""
        self.mjc_jnt_to_newton_dof: wp.array2d[wp.int32] | None = None
        """Mapping from MuJoCo [world, joint] to Newton DOF index. Shape [nworld, njnt], dtype int32."""
        self.mjc_dof_to_newton_dof: wp.array2d[wp.int32] | None = None
        """Mapping from MuJoCo [world, dof] to Newton DOF index. Shape [nworld, nv], dtype int32."""
        self.newton_dof_to_body: wp.array[wp.int32] | None = None
        """Mapping from Newton DOF index to child body index. Shape [joint_dof_count], dtype int32."""
        self.mjc_mocap_to_newton_jnt: wp.array2d[wp.int32] | None = None
        """Mapping from MuJoCo [world, mocap] to Newton joint index. Shape [nworld, nmocap], dtype int32."""
        # Per kinematic root weld: Newton root joint and body [nworld, nweld], MuJoCo weld equality [nweld].
        self._kinematic_weld_jnt: wp.array2d[wp.int32] | None = None
        self._kinematic_weld_body: np.ndarray | None = None
        self._kinematic_weld_eq: wp.array[wp.int32] | None = None
        self._kinematic_weld_eq_np: np.ndarray | None = None
        self._kinematic_unsupported_bodies: np.ndarray | None = None
        self._root_bodies: np.ndarray | None = None
        # Active welds per world that njmax has rows for, or None if unbounded.
        self._kinematic_weld_capacity: int | None = None
        self._jnt_mocap: wp.array[wp.int32] | None = None
        self._jointless_body_ids: wp.array[wp.int32] | None = None
        self._jointless_body_joints: wp.array2d[wp.int32] | None = None
        self._kinematic_mocap_root_bodies: np.ndarray | None = None
        # World twist of each mocap root at its origin [nworld, nmocap], when contact friction must see it.
        self._mocap_twist: wp.array2d[wp.spatial_vector] | None = None
        # Geoms that take a mocap root's twist as MuJoCo surface velocity, with MuJoCo contacts.
        self._mocap_geoms: wp.array[wp.int32] | None = None
        # Physical qpos0 inertia scratch for computing constants with kinematic roots locked.
        self._physical_dof_M0: wp.array2d[float] | None = None
        self._notify_qpos_saved: wp.array2d[float] | None = None
        self._mocap_root_moved: wp.array[wp.bool] | None = None
        self.mjc_actuator_ctrl_source: wp.array[wp.int32] | None = None
        """Control source for each MuJoCo actuator.

        Values: 0=JOINT_TARGET (uses joint_target_q/joint_target_qd), 1=CTRL_DIRECT (uses mujoco.ctrl)
        Shape [nu], dtype int32."""
        self.mjc_actuator_to_newton_idx: wp.array[wp.int32] | None = None
        """Mapping from MuJoCo actuator to Newton index.

        For JOINT_TARGET: sign-encoded DOF index (>=0: position, -1: unmapped, <=-2: velocity with -(idx+2))
        For CTRL_DIRECT: MJCF-order index into control.mujoco.ctrl array

        Shape [nu], dtype int32."""
        self.mjc_actuator_to_newton_target_q_idx: wp.array[wp.int32] | None = None
        """Per-actuator coordinate lookup for target conversion.

        For position actuators, entries index :attr:`Control.joint_target_q` using
        :attr:`Model.joint_target_q_start`. For BALL-joint velocity actuators, entries index the
        current quaternion in :attr:`State.joint_q` using :attr:`Model.joint_q_start`, so the
        target velocity can be rotated into MuJoCo's current ball-joint frame. ``-1`` means unused.
        Note that the BALL velocity case reuses this existing target-q lookup slot.
        Shape ``[nu]``, dtype ``int32``."""
        self.mjc_actuator_to_target_q_axis_idx: wp.array[wp.int32] | None = None
        """Angular-axis selector (``0``/``1``/``2``) for BALL-joint position and
        velocity actuators, ``-2`` for a scalar POSITION_VELOCITY actuator that applies both
        gains, ``-1`` otherwise. Shape ``[nu]``."""
        self._held_target_q: wp.array2d[wp.float32] | None = None
        self._held_target_qd: wp.array2d[wp.float32] | None = None
        self.mjc_actuator_to_newton_ball_jnt: wp.array[wp.int32] | None = None
        """Per-actuator template-world Newton joint index for BALL-joint actuators, ``-1`` otherwise.

        The control kernel uses this to read the current world's child-anchor rotation from
        ``joint_X_c[world * joints_per_world + jnt % joints_per_world]``.
        Shape ``[nu]``, dtype ``int32``."""
        self._mjc_actuator_effort_limited: wp.array2d[wp.int32] | None = None
        """``1`` for BALL-joint actuators whose force range follows ``joint_effort_limit`` at runtime
        (MuJoCo force-limits the actuator and that world did not author the range), ``0`` otherwise.
        Shape ``[world_count, nu]``, dtype ``int32``."""
        self.mjc_eq_to_newton_eq: wp.array2d[wp.int32] | None = None
        """Mapping from MuJoCo [world, eq] to Newton equality constraint index.

        Corresponds to the equality constraints that are created in MuJoCo from Newton's equality constraints.
        A value of -1 indicates the entry is unmapped -- the MuJoCo constraint was synthesized from a loop-closure
        joint (CONNECT or WELD) rather than from an explicit Newton equality constraint. For CONNECT-only
        entries see :attr:`mjc_eq_to_newton_jnt`.

        Shape [nworld, neq], dtype int32."""
        self.mjc_eq_to_newton_jnt: wp.array2d[wp.int32] | None = None
        """Mapping from MuJoCo [world, eq] to Newton joint index for CONNECT constraints only.

        Corresponds to the CONNECT equality constraints synthesized from
        loop-closure joints (revolute or ball) that have no associated
        articulation (``joint_articulation == -1``).  WELD constraints
        (from FIXED loop joints) are excluded — their ``eq_data`` is
        managed entirely by MuJoCo and must not be overwritten by the
        CONNECT anchor kernels.  A value of -1 indicates an unmapped
        entry (either an explicit Newton equality constraint or a WELD).

        Shape [nworld, neq], dtype int32."""
        self.mjc_eq_to_newton_joint_mimic: wp.array2d[wp.int32] | None = None
        """Mapping from MuJoCo [world, eq] to Newton mimic follower joint index.

        Corresponds to equality constraints created from joint-owned mimic
        metadata. A value of -1 indicates an unmapped equality constraint.

        Shape [nworld, neq], dtype int32."""
        self.mjc_tendon_to_newton_tendon: wp.array2d[wp.int32] | None = None
        """Mapping from MuJoCo [world, tendon] to Newton tendon index.

        Shape [nworld, ntendon], dtype int32."""
        self.mjc_pair_to_newton_pair: wp.array2d[wp.int32] | None = None
        """Mapping from MuJoCo [world, pair] to Newton contact pair row index.

        Records, for every ``spec.add_pair()`` in :meth:`_init_pairs`, which Newton
        ``mujoco:pair_*`` row produced that MuJoCo pair. Template-world rows are
        resolved by rank within each world, so each world reads its own replicated
        row; global rows (``pair_world`` < 0) are read at their absolute index by
        every world. A value of -1 indicates an unmapped slot.

        Shape [nworld, npair], dtype int32."""
        self.mjc_actuator_to_newton_actuator: wp.array2d[wp.int32] | None = None
        """Mapping from MuJoCo ``[world, actuator]`` to Newton ``mujoco:actuator`` row.

        A value of -1 marks a ``JOINT_TARGET`` actuator without an authored ``mujoco:actuator`` row.

        Shape [nworld, nu], dtype int32."""
        self.body_free_qd_start: wp.array[wp.int32] | None = None
        """Per-body mapping to the free-joint qd_start index (or -1 if not free)."""

        # --- Conditional mappings ---
        self.newton_shape_to_mjc_geom: wp.array[wp.int32] | None = None
        """Inverse mapping from Newton shape index to MuJoCo geom index. Only created when use_mujoco_contacts=False. Shape [nshape], dtype int32."""

        # --- Helper arrays for actuator types ---

        # --- Internal state for connect constraint anchor computation ---
        self.has_connect_constraints: bool = False
        """Whether the model contains any CONNECT equality constraints."""
        self.has_jnt_connect_constraints: bool = False
        """Whether the model contains CONNECT constraints synthesized from loop-closure joints (revolute or ball)."""
        self.connect_constraint_X_rel: wp.array2d[wp.transform] | None = None
        """Relative body pose ``inv(X_body2) * X_body1`` at the reference pose per MuJoCo CONNECT row, shape ``[world_count, neq]``."""
        self.jnt_connect_hinge_side: wp.array2d[wp.int32] | None = None
        """Side (``-1`` or ``+1``) along the hinge axis of revolute loop-joint CONNECT rows, ``0`` otherwise, shape ``[world_count, neq]``."""

        # Scratch allocated once after the MuJoCo model mappings are available
        # so notify_model_changed() only records device work during capture.
        self._notify_ref_q: wp.array[float] | None = None
        self._notify_ref_qd: wp.array[float] | None = None
        self._body_tree_joint: wp.array[wp.int32] | None = None
        """Incoming articulation joint of each body, ``-1`` for none, shape ``[body_count]``."""
        # MuJoCo actuators whose dampratio placeholder is resolved on every constants refresh.
        self._dampratio_actuators: list[int] | None = None
        self._dampratio_actuator_ids: wp.array[wp.int32] | None = None
        # Scalar-joint and tendon actuators resolved from set_const_0's inverse weights, with their DOF or tendon.
        self._dampratio_invweight_actuators: frozenset[int] = frozenset()
        self._dampratio_invweight_ids: wp.array[wp.int32] | None = None
        self._dampratio_invweight_dofs: wp.array[wp.int32] | None = None
        self._dampratio_invweight_tendons: wp.array[wp.int32] | None = None
        # Whether no welded root is kinematic; None once captured notifications publish flags the host can't see.
        self._kinematic_roots_dynamic: bool | None = False
        self._actuator_dampratio: wp.array2d[float] | None = None
        self._dampratio_moment: wp.array2d[float] | None = None
        self._dampratio_inv_mass_moment: wp.array2d[float] | None = None
        self._notify_body_flags: wp.array[wp.int32] | None = None
        self._notify_joint_armature: wp.array[float] | None = None
        self._notify_joint_rest_q: wp.array[float] | None = None
        self._joint_limit_solref_snapshot: wp.array[wp.vec2] | None = None

        if use_mujoco_contacts and model._has_body_variants:
            # MuJoCo compiles one geom per shape; it cannot follow a variant row's shape.
            raise NotImplementedError(
                "SolverMuJoCo supports body variants only with Newton contacts; set use_mujoco_contacts=False."
            )
        self._flex_particles = flex._flex_particles(model)
        """Mask of the particles simulated as MuJoCo flex vertices."""
        if not use_mujoco_contacts and self._flex_particles.any():
            raise ValueError(
                "SolverMuJoCo simulates particles of springs, triangles, and tetrahedra as MuJoCo flexes, "
                "which requires use_mujoco_contacts=True; Newton contacts are not applied to flex particles."
            )
        self._use_mujoco_contacts = use_mujoco_contacts
        """Whether MuJoCo handles collision detection."""

        flags = {
            name: bool(getattr(mujoco_attrs, f"flag_{name}").numpy()[0])
            if mujoco_attrs is not None and hasattr(mujoco_attrs, f"flag_{name}")
            else default
            for name, default in self._FLAG_DEFAULTS.items()
        }
        if enable_sleeping and not flags["island"]:
            raise ValueError("enable_sleeping=True requires island detection (island flag enabled).")
        if enable_multiccd is None:
            enable_multiccd = flags["multiccd"]
        if disable_contacts is None:
            disable_contacts = not flags["contact"]
        if use_mujoco_cpu and not use_mujoco_contacts and not disable_contacts:
            raise ValueError("use_mujoco_cpu=True requires use_mujoco_contacts=True.")
        if disable_sensors is None:
            disable_sensors = not flags["sensor"]
        flags.update(multiccd=enable_multiccd, contact=not disable_contacts, sensor=not disable_sensors)
        # MuJoCo flag that disables the welds holding kinematic roots, if any.
        self._kinematic_weld_disabled_by = next((f for f in ("constraint", "equality") if not flags[f]), None)
        disableflags = sum(
            int(getattr(mujoco.mjtDisableBit, f"mjDSBL_{name.upper()}"))
            for name in self._DISABLE_FLAGS
            if not flags[name]
        )
        enableflags = sum(
            int(getattr(mujoco.mjtEnableBit, f"mjENBL_{name.upper()}")) for name in self._ENABLE_FLAGS if flags[name]
        )

        if enable_sleeping:
            enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
        self.use_mujoco_cpu = use_mujoco_cpu
        # Compiled midphase boxes and inertial frames; every BVH refit starts from these.
        self._canonical_bvh_aabb: np.ndarray | None = None
        self._canonical_body_ipos: np.ndarray | None = None
        self._canonical_body_iquat: np.ndarray | None = None
        if use_mujoco_contacts:
            mujoco_attrs_for_warn = getattr(model, "mujoco", None)
            solref_mode_attr = (
                getattr(mujoco_attrs_for_warn, "solref_mode", None) if mujoco_attrs_for_warn is not None else None
            )
            if solref_mode_attr is not None:
                force_space_shapes = int(np.count_nonzero(solref_mode_attr.numpy() == SOLREF_MODE_FORCE_SPACE))
                if force_space_shapes > 0:
                    warnings.warn(
                        f"{force_space_shapes} shape(s) have mujoco.solref_mode == SOLREF_MODE_FORCE_SPACE "
                        "but SolverMuJoCo is running with use_mujoco_contacts=True. The per-contact "
                        "body_invweight0 override only fires with Newton contacts "
                        "(use_mujoco_contacts=False); with MuJoCo contacts these shapes silently fall back to "
                        "the legacy convert_solref(ke, kd, 1, 1) approximation and shape_material_ke/kd "
                        "will not behave as force-space gains. See "
                        "docs/solvers/mujoco.rst > 'Shape-material contact stiffness and damping'.",
                        NewtonWarning,
                        stacklevel=2,
                    )
        if separate_worlds is None:
            separate_worlds = model.world_count > 1
            if separate_worlds and use_mujoco_cpu:
                raise ValueError(
                    f"SolverMuJoCo with use_mujoco_cpu=True supports only single-world models; got "
                    f"world_count={model.world_count}. Use use_mujoco_cpu=False to simulate multiple worlds."
                )
        # Buffers for the fast-path contact conversion optimisation.
        # See _convert_contacts_to_mjwarp / convert_newton_contacts_to_mjwarp_kernel.
        # Initialised before _convert_to_mjc because notify_model_changed (called
        # during conversion) may call _invalidate_contact_fast_path.
        #
        # Allocate the generation and count buffers before conversion because
        # notify_model_changed() may invalidate them during conversion. The
        # contact map is allocated below once the converted capacity is known.
        self._contact_tid_to_cid: wp.array[wp.int32] | None = None
        # Contact solref before the heightfield push-out limit, per source contact.
        self._contact_unlimited_solref: wp.array[wp.vec2] | None = None
        # Hydroelastic patch response; see _init_hydroelastic_patch_response.
        self._hydroelastic_shape_enabled: wp.array[bool] | None = None
        self._hydroelastic_pressure: wp.array[bool] | None = None
        self._converted_contact_set: wp.array[ConvertedContactSet] | None = None
        self._mjw_qfrc_frictionloss: wp.array2d[wp.float32] | None = None
        self._mjw_residual_m_qacc: wp.array2d[wp.float32] | None = None
        self._last_contact_generation = wp.full(1, _GENERATION_SENTINEL, dtype=wp.int32, device=self.device)
        self._last_nacon_count = wp.zeros(1, dtype=wp.int32, device=self.device)
        # Reset by the conversion finalizer, avoiding a memset before each pass.
        self._contact_count = wp.zeros(1, dtype=wp.int32, device=self.device)
        # Placeholder for collect_overflow_kernel's rigid_contact_count arg when contacts is None.
        self._zero_contact_count = wp.zeros(1, dtype=wp.int32, device=self.device)
        # Track the Contacts instance and its capacity.  Any change to these
        # invariants invalidates the cached tid_to_cid mapping because the
        # cached tid values would refer to a different input buffer.
        # Note: we key on id(contacts.contact_generation) (a stable per-Contacts
        # device array) rather than id(contacts).  Empirically, keying on the
        # outer Contacts wrapper produces broken binaries in the dexsuite
        # workload (root cause unclear; the inner array's id is what works).
        self._last_contacts_id: int | None = None
        self._last_rigid_contact_max: int | None = None

        # One-shot dedup for ``_update_solref_from_invweight0``'s authored
        # ``mujoco.solreflimit`` domain validator. Joint force notifications
        # (including the legacy broad DOF flag) re-arm it on both backends.
        self._raw_solreflimit_validated: bool = False

        self._compiled_mesh_shape_indices = np.empty(0, dtype=np.int32)
        self._compiled_mesh_shape_scales = np.empty((0, 3), dtype=np.float32)

        # Retain published gains/modes for constant refreshes and track edits
        # separately from their numerical values. Imported MJCF defaults may use
        # any builder configuration, so no particular gain pair marks provenance.
        self._joint_limit_ke_snapshot = (
            np.array(model.joint_limit_ke.numpy(), copy=True) if model.joint_limit_ke is not None else None
        )
        self._joint_limit_kd_snapshot = (
            np.array(model.joint_limit_kd.numpy(), copy=True) if model.joint_limit_kd is not None else None
        )
        mujoco_attrs = getattr(model, "mujoco", None)
        solreflimit_mode = getattr(mujoco_attrs, "solreflimit_mode", None) if mujoco_attrs is not None else None
        self._solreflimit_mode_snapshot = (
            np.array(solreflimit_mode.numpy(), copy=True) if solreflimit_mode is not None else None
        )
        gain_baseline = getattr(mujoco_attrs, "solreflimit_gain_baseline", None) if mujoco_attrs is not None else None
        if (
            gain_baseline is not None
            and self._solreflimit_mode_snapshot is not None
            and self._joint_limit_ke_snapshot is not None
            and self._joint_limit_kd_snapshot is not None
        ):
            gain_baseline_np = gain_baseline.numpy()
            if (
                gain_baseline_np.shape == (self._joint_limit_ke_snapshot.shape[0], 2)
                and self._joint_limit_kd_snapshot.shape == self._joint_limit_ke_snapshot.shape
                and self._solreflimit_mode_snapshot.shape == self._joint_limit_ke_snapshot.shape
            ):
                baseline_valid = (self._solreflimit_mode_snapshot == SOLREF_MODE_MJCF_DEFAULT) & np.all(
                    np.isfinite(gain_baseline_np), axis=1
                )
                self._joint_limit_ke_snapshot[baseline_valid] = gain_baseline_np[baseline_valid, 0]
                self._joint_limit_kd_snapshot[baseline_valid] = gain_baseline_np[baseline_valid, 1]

        with wp.ScopedTimer("convert_model_to_mujoco", active=False):
            self._convert_to_mjc(
                model,
                enableflags=enableflags,
                disableflags=disableflags,
                disable_contacts=disable_contacts,
                separate_worlds=separate_worlds,
                njmax=njmax,
                njmax_nnz=njmax_nnz,
                nconmax=nconmax,
                iterations=iterations,
                ls_iterations=ls_iterations,
                ccd_iterations=ccd_iterations,
                sdf_iterations=sdf_iterations,
                noslip_iterations=noslip_iterations,
                noslip_tolerance=noslip_tolerance,
                cone=cone,
                jacobian=jacobian,
                impratio=impratio,
                tolerance=tolerance,
                ls_tolerance=ls_tolerance,
                ccd_tolerance=ccd_tolerance,
                sleep_tolerance=sleep_tolerance,
                density=density,
                viscosity=viscosity,
                wind=wind,
                magnetic=magnetic,
                solver=solver,
                integrator=integrator,
                target_filename=save_to_mjcf,
                include_sites=include_sites,
                skip_visual_only_geoms=skip_visual_only_geoms,
            )
        self._compact_stale_contacts = bool(self.mjw_model.nacttrnbody or self.mjw_model.flg_adhesion)
        if not use_mujoco_contacts:
            # Persistent mappings must be initialized outside step(), which may
            # first run inside a CUDA graph that is discarded without replay.
            self._create_inverse_shape_mapping()
            map_size = self.mjw_data.naconmax
            if self._compact_stale_contacts or (
                model._texture_sdf_data is not None and model._texture_sdf_data.shape[0] > 0
            ):
                source_size = model.rigid_contact_max
                map_size = max(map_size, _estimate_rigid_contact_max(model) if source_size is None else source_size)
            self._contact_tid_to_cid = wp.full(map_size, -1, dtype=wp.int32, device=self.device)
            self._contact_unlimited_solref = wp.zeros(map_size, dtype=wp.vec2, device=self.device)
            if not use_mujoco_cpu:
                self._init_hydroelastic_patch_response(map_size)
        if self._kinematic_root_mode_omitted:
            # The roots the coming "mocap" default changes: roots with mass that lose their weld and, with contacts,
            # mocap roots whose contacts it gives the root's velocity.
            changed = self._mocap_default_welded_roots + (0 if disable_contacts else self._mocap_default_mocap_roots)
            if changed:
                warn_deprecation(
                    f"SolverMuJoCo was created without kinematic_root_mode, which is deprecated in Newton 1.10: the "
                    f"default will change from 'weld' to 'mocap', which changes {changed} kinematic root(s) per world in "
                    "this model. 'mocap' exports kinematic roots with mass as MuJoCo mocap bodies without welds: "
                    "such a root pushes or lifts bodies only by penetrating them, switching it to dynamic at runtime "
                    "raises ValueError, and joint targets and joint actuators on its joint are not created. It also "
                    "gives the contacts of mocap roots their velocity. Pass kinematic_root_mode='weld' to keep the "
                    "current behavior, which roots that push or lift, such as moving platforms, need, or 'mocap' to "
                    "adopt the new default; see 'Kinematic root mode' in the SolverMuJoCo documentation."
                )
        if kinematic_root_mode == "mocap" and not disable_contacts and np.any(self._kinematic_mocap_root_bodies):
            # MuJoCo holds no velocity for a mocap body; contact friction takes it from this twist.
            self._mocap_twist = wp.zeros(
                (self.mjw_data.nworld, self.mj_model.nmocap), dtype=wp.spatial_vector, device=model.device
            )
            if use_mujoco_contacts:
                self._init_mocap_geom_surfacevel()
            # The initial push ran before the twist existed.
            self._update_mjc_data(self.mjw_data, model)
        self._initial_model_sync = False
        self._update_data_interval = 1 if update_data_interval is None else update_data_interval
        self._step = 0
        # Steps that skip the joint state still push and pass through what follows the input state. Body flags
        # may change in a replayed graph, so this covers every body that can turn kinematic.
        self._kinematic_possible = (
            self._kinematic_weld_eq is not None
            or self._jnt_mocap is not None
            or bool((model.body_flags.numpy() & int(BodyFlags.KINEMATIC)).any())
        )
        self._any_pinned = bool((self._particle_qpos_adr.numpy() < 0).any())
        # Ball-joint forces are converted with the joint's orientation, so every step converts them again.
        self._has_ball = bool((model.joint_type.numpy() == int(JointType.BALL)).any())

        if self.mjw_model is not None:
            self.mjw_model.opt.run_collision_detection = use_mujoco_contacts
            self.mjw_model.opt.run_qacc_smooth = run_qacc_smooth
        if use_speculative_contacts:
            if self.mjw_model.opt.integrator not in (
                mujoco.mjtIntegrator.mjINT_EULER,
                mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
            ):
                raise ValueError("use_speculative_contacts=True requires Euler or implicitfast integration.")
            self._allocate_speculative_contact_buffers()
        self._empty_mesh_recovery = empty_mesh_recovery(model.device.alias)
        if (
            not use_mujoco_contacts
            and self.mj_model.opt.integrator == mujoco.mjtIntegrator.mjINT_RK4
            and not self.mj_model.opt.disableflags
            & (mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
        ):
            warnings.warn(
                "SolverMuJoCo with RK4 and Newton contacts does not refresh contact geometry at intermediate "
                "states, which can reduce contact accuracy. Use integrator='implicitfast' or "
                "use_mujoco_contacts=True.",
                NewtonWarning,
                stacklevel=2,
            )

    def _init_mocap_geom_surfacevel(self):
        """Let MuJoCo's own contacts take the twist of kinematic mocap roots from ``geom_surfacevel``."""
        m = self.mj_model
        newton_body = self.mjc_body_to_newton.numpy()[0]
        # Bodies that a kinematic mocap root carries rigidly; MuJoCo orders parents first.
        carried = np.zeros(m.nbody, dtype=bool)
        carried[newton_body >= 0] = self._kinematic_mocap_root_bodies[newton_body[newton_body >= 0]]
        for body in range(1, m.nbody):
            carried[body] |= carried[m.body_parentid[body]] and m.body_dofnum[body] == 0
        self._mocap_geoms = wp.array(np.flatnonzero(carried[m.geom_bodyid]), dtype=wp.int32, device=self.model.device)
        self.mjw_model.geom_surfacevel = wp.zeros(
            (self.mjw_data.nworld, m.ngeom), dtype=self.mjw_model.geom_surfacevel.dtype, device=self.model.device
        )
        # MuJoCo applies geom_surfacevel only with this flag.
        self.mjw_model.flg_surfacevel = True
        m.flg_surfacevel = True

    def _allocate_speculative_contact_buffers(self):
        count = self.mjw_data.naconmax
        self._speculative_clearance = wp.zeros(count, dtype=float, device=self.device)
        self._speculative_dim = wp.empty(count, dtype=int, device=self.device)
        self._speculative_solref = wp.empty(count, dtype=wp.vec2, device=self.device)
        self._speculative_solimp = wp.empty(count, dtype=vec5, device=self.device)

    @contextmanager
    def _scoped_deterministic_config(self):
        """Apply solver-local determinism for lazily-created MJWarp kernels."""
        original_mode = wp.config.deterministic
        original_max_records = wp.config.deterministic_max_records
        try:
            # Lazy native factories explicitly select supported reductions.
            wp.config.deterministic = wp.DeterministicMode.NOT_GUARANTEED
            wp.config.deterministic_max_records = 0
            yield
        finally:
            wp.config.deterministic = original_mode
            wp.config.deterministic_max_records = original_max_records

    @contextmanager
    def _scoped_mujoco_warp_execution(self):
        """Prepare and apply all solver-local MJWarp compilation options."""
        self._apply_module_options()
        with self._scoped_deterministic_config():
            yield

    @event_scope
    def _mujoco_warp_step(self):
        if not self._use_speculative_contacts:
            self._mujoco_warp.step(self.mjw_model, self.mjw_data)
            return
        model, data = self.mjw_model, self.mjw_data
        if model.opt.integrator not in (
            self._mujoco.mjtIntegrator.mjINT_EULER,
            self._mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
        ):
            raise ValueError("use_speculative_contacts=True requires Euler or implicitfast integration.")
        contact = data.contact
        wp.launch(
            speculative.prepare_contacts,
            dim=data.naconmax,
            inputs=[
                data.nacon,
                model.opt.timestep,
                contact.worldid,
                contact.dist,
                contact.includemargin,
                contact.dim,
                contact.solref,
                contact.solimp,
                self._speculative_clearance,
                self._speculative_dim,
                self._speculative_solref,
                self._speculative_solimp,
            ],
            device=self.device,
        )
        self._mujoco_warp.step1(model, data)
        wp.launch(
            speculative.set_contact_targets,
            dim=data.naconmax,
            inputs=[
                data.nacon,
                model.opt.timestep,
                contact.worldid,
                self._speculative_clearance,
                contact.efc_address,
                contact.dist,
                contact.includemargin,
                data.efc.vel,
                data.efc.pos,
                data.efc.aref,
            ],
            device=self.device,
        )
        self._mujoco_warp.step2(model, data)

    @event_scope
    @override
    def step(
        self,
        state_in: State,
        state_out: State,
        control: Control,
        contacts: Contacts | None,
        dt: float,
        *,
        observables: SolverBase.Observables | None = None,
        state_in_flags: StateFlags | int = StateFlags.ALL,
        state_out_flags: StateFlags | int = StateFlags.ALL,
    ) -> None:
        """Advance the simulation by one timestep.

        Follows a three-phase push-integrate-pull cycle:

        1. **Push** — transfer ``state_in`` and ``control`` to MuJoCo's working
           data.  When ``use_mujoco_contacts=False``, ``contacts`` are also
           converted and fed to MuJoCo Warp before the integrator runs.
        2. **Integrate** — run MuJoCo (CPU) or MuJoCo Warp (GPU) forward by
           ``dt`` seconds.
        3. **Pull** — populate ``state_out`` from the integrated MuJoCo data.
           Request ``ObservableKind.CONTACT_F`` to export contact geometry and
           forces into the supplied contacts and observables.

        **Overflow detection** — capacity overflows (contacts dropped, constraint
        buffer exceeded, broadphase clipped) are reported through
        ``Observables.overflow``, a per-world ``int32`` bitmask.  Allocate it
        with :meth:`observables` using ``ObservableKind.OVERFLOW`` and pass
        the container to this method, then read the bitmask after each step (or
        after :func:`warp.capture_launch` when using CUDA graphs).  The request
        is only supported with MuJoCo Warp (``use_mujoco_cpu=False``)::

            observables = solver.observables({solver.ObservableKind.OVERFLOW})
            solver.step(state_in, state_out, control, contacts, dt, observables=observables)
            overflow = observables.overflow.numpy()
            if overflow[0] & newton.solvers.SolverMuJoCo.OverflowBits.SOLVER_NCONMAX:
                # runtime contacts exceeded nconmax — increase nconmax
                ...

        Bits 0-15 carry MuJoCo Warp's own
        ``mujoco_warp.OverflowType`` flags (``NEFC``, ``NJMAX_NNZ``,
        ``BROADPHASE``, …).  The bits Newton adds are
        :attr:`SolverMuJoCo.OverflowBits.CONTACT_PIPELINE`, set when the Newton
        collision pipeline dropped contacts beyond ``rigid_contact_max``, and
        :attr:`SolverMuJoCo.OverflowBits.SOLVER_NCONMAX`, set when runtime
        contacts exceeded ``nconmax``. The bitmask is reset at every step so
        it always reflects the current step only.  Steps that are not passed the
        container leave it unchanged.

        See :ref:`mujoco_overflow_observable` for the bit layout, public flag
        names, and shared-buffer attribution.

        Args:
            state_in: Input state for this step.
            state_out: Output state written by this step.
            control: Joint targets and feedforward forces. A missing ``joint_f``
                counts as zero forces; actuators whose target array is missing
                keep their previous control.
            contacts: Contact storage. MuJoCo Warp consumes Newton collision input
                when ``use_mujoco_contacts=False``. With MuJoCo collision detection,
                supply output storage when ``CONTACT_F`` is requested.
            dt: Timestep in seconds.
            observables: Optional solver observable arrays allocated by
                :meth:`observables`.
            state_in_flags: :class:`~newton.StateFlags` of the ``state_in``
                attributes the step reads; leave one out only if nothing changed
                it since this solver's previous step wrote it or skipped writing
                it. Without the joint or particle state, MuJoCo continues from
                its own. Without ``BODY_F``, ``JOINT_F`` and ``PARTICLE_F``, it
                applies the previous step's forces again, as forces written once
                before a sequence of substeps act on every substep; ball-joint
                forces, which turn with the joint, are converted again, and the
                :attr:`~newton.Model.body_gravity_scale` force follows the model.
                Kinematic joints, pinned particles and the control targets are
                always read. ``use_mujoco_contacts=False`` places Newton contacts
                at ``state_in.body_q`` and requires ``BODY_Q``.
            state_out_flags: :class:`~newton.StateFlags` of the ``state_out``
                attributes that the caller or the next step reads. Without
                ``BODY_Q`` or ``BODY_QD`` the step skips the forward kinematics,
                and without the joint or particle state it skips pulling it; the
                skipped attributes may keep their previous contents.
                :func:`newton.eval_fk` recovers a skipped body state only from a
                joint state that was written. Before editing or resetting the
                state or the model, write the state in the step before and read
                it in the step after.

                ``JOINT_Q`` and ``JOINT_QD``, ``PARTICLE_Q`` and ``PARTICLE_QD``,
                and the force inputs are each read and written together, and
                the body state also writes the joint state. Native MuJoCo
                (``use_mujoco_cpu=True``) reads and writes the joint and particle
                state on every step.

        Raises:
            ValueError: If ``SOLVER_RESIDUAL`` is requested but the solver options changed after allocation
                so that it is no longer supported. The step does not advance the simulation in that case.
        """
        self.validate_observables(observables, contacts)
        if observables is not None and observables.is_requested(SolverBase.ObservableKind.SOLVER_RESIDUAL):
            # Check before the backend advances its data, so a rejected step leaves the solver untouched.
            self._require_solver_residual_support()
        in_flags, out_flags = int(state_in_flags), int(state_out_flags)
        read_joints = bool(in_flags & _JOINT_STATE_FLAGS)
        read_particles = bool(in_flags & _PARTICLE_STATE_FLAGS)
        read_forces = bool(in_flags & _FORCE_FLAGS)
        # The deprecated update_data_interval pushes nothing between its syncs.
        sync = self._update_data_interval > 0 and self._step % self._update_data_interval == 0
        update_body_state = bool(out_flags & StateFlags.BODY)
        # Forward kinematics reads the joint state.
        write_joints = update_body_state or bool(out_flags & _JOINT_STATE_FLAGS)
        write_particles = bool(out_flags & _PARTICLE_STATE_FLAGS)
        if not (in_flags & StateFlags.BODY_Q or self.use_mujoco_cpu or self.mjw_model.opt.run_collision_detection):
            raise ValueError(
                "use_mujoco_contacts=False places Newton contacts at state_in.body_q; include StateFlags.BODY_Q "
                "in state_in_flags."
            )
        if (
            not read_joints
            and isinstance(observables, self.Observables)
            and observables.is_requested(self.ObservableKind.QACC_SMOOTH)
        ):
            raise ValueError(
                "ObservableKind.QACC_SMOOTH converts with the joint state of state_in; include StateFlags.JOINT_Q and "
                "StateFlags.JOINT_QD in state_in_flags."
            )
        self._require_unreduced_contacts(contacts)
        if (
            self._update_data_interval != 1
            and isinstance(observables, self.Observables)
            and observables.is_requested(self.ObservableKind.QACC_SMOOTH)
        ):
            raise ValueError(
                "ObservableKind.QACC_SMOOTH requires synchronizing MuJoCo data from the input state on every step; "
                "do not pass the deprecated update_data_interval."
            )
        if self._use_speculative_contacts and (not math.isfinite(dt) or dt <= 0.0):
            raise ValueError("use_speculative_contacts=True requires a finite positive timestep.")
        if self.use_mujoco_cpu:
            # Native MuJoCo always round-trips the joint and particle state, which is consistent with any flags.
            self._apply_mjc_control(self.model, state_in, control, self.mj_data, push_forces=read_forces)
            if sync:
                # XXX updating the mujoco state at every step may introduce numerical instability
                self._update_mjc_data(self.mj_data, self.model, state_in)
            self._update_kinematic_weld_references()
            self.mj_model.opt.timestep = dt
            needs_body_observables = observables is not None and (
                observables.is_requested(SolverBase.ObservableKind.BODY_QDD)
                or observables.is_requested(SolverBase.ObservableKind.BODY_PARENT_F)
            )
            needs_contact_observables = observables is not None and observables.is_requested(
                SolverBase.ObservableKind.CONTACT_F
            )
            if needs_body_observables or (
                needs_contact_observables and self.mj_model.opt.integrator == self._mujoco.mjtIntegrator.mjINT_RK4
            ):
                self._step_mujoco_cpu_with_observables(state_out, observables)
            else:
                self._mujoco.mj_step(self.mj_model, self.mj_data)
                if needs_contact_observables:
                    # After non-RK4 integration, mj_data retains the input contact geometry and forces.
                    self._populate_contact_observables(
                        observables.contacts, observables.contact_f, warning_stacklevel=5
                    )
            if observables is not None and observables.is_requested(SolverBase.ObservableKind.SOLVER_ITERATIONS):
                self._update_solver_iterations_cpu(observables)
            if observables is not None and observables.is_requested(SolverBase.ObservableKind.SOLVER_RESIDUAL):
                self._update_solver_residual_cpu(observables)
            self._update_newton_state(
                self.model,
                state_out,
                self.mj_data,
                state_prev=state_in,
                observables=observables,
                update_body_state=update_body_state,
            )
        else:
            with wp.ScopedDevice(self.model.device), self._scoped_mujoco_warp_execution():
                self._update_rne_postconstraint(observables)
                convert_contacts = not self.mjw_model.opt.run_collision_detection
                if convert_contacts:
                    # Reject the contacts before the push replaces the inputs later steps may keep.
                    self._validate_newton_contacts(contacts)
                # Clearing d.overflow before the step makes observables.overflow reflect only
                # the current step (d.overflow uses |= accumulation).
                self._push_inputs_to_mjwarp(
                    state_in,
                    control,
                    dt,
                    push_joints=sync and read_joints,
                    push_particles=sync and read_particles,
                    sync=sync,
                    push_forces=read_forces,
                    read_joints=read_joints,
                    pass_through=None if write_joints else state_out,
                )
                self._update_kinematic_weld_references()
                if convert_contacts:
                    self._convert_contacts_to_mjwarp(self.model, state_in, contacts)
                self._mujoco_warp_step()
                if observables is not None and observables.is_requested(SolverBase.ObservableKind.SOLVER_ITERATIONS):
                    self._update_solver_iterations(observables)
                if observables is not None and observables.is_requested(SolverBase.ObservableKind.SOLVER_RESIDUAL):
                    self._update_solver_residual(observables)
                if observables is not None and observables.is_requested(self.ObservableKind.OVERFLOW):
                    # Pipeline overflow is relevant only when Newton supplies collision input.
                    newton_contacts = int(not self.mjw_model.opt.run_collision_detection and contacts is not None)
                    if newton_contacts:
                        rigid_contact_count = contacts.rigid_contact_count
                        rigid_contact_max = contacts.rigid_contact_max
                    else:
                        rigid_contact_count = self._zero_contact_count
                        rigid_contact_max = 0
                    # Report each MuJoCo world in the entry of the Newton world it simulates; a
                    # single world that simulates global entities reports in the global entry.
                    overflow_out = observables.overflow
                    overflow_out.zero_()
                    if self._option_world < 0:
                        world_count = self.model.world_count
                        overflow_out = overflow_out[world_count : world_count + 1]
                    wp.launch(
                        collect_overflow_kernel,
                        dim=self.mjw_data.nworld,
                        inputs=[
                            rigid_contact_count,
                            rigid_contact_max,
                            self._last_nacon_count
                            if self._compact_stale_contacts
                            or (newton_contacts and contacts._mesh_recovery_contacts is not None)
                            else rigid_contact_count,
                            self.mjw_data.naconmax,
                            newton_contacts,
                            self.mjw_data.overflow,
                        ],
                        outputs=[overflow_out],
                        device=self.model.device,
                    )
                if observables is not None and observables.is_requested(SolverBase.ObservableKind.CONTACT_F):
                    observable_contacts = observables.contacts
                    if observable_contacts is None:
                        raise ValueError("Contact storage is missing from solver observables.")
                    self._populate_contact_observables(
                        observable_contacts,
                        observables.contact_f,
                        preserve_geometry=not self.mjw_model.opt.run_collision_detection,
                    )
                self._update_newton_state(
                    self.model,
                    state_out,
                    self.mjw_data,
                    state_prev=state_in,
                    observables=observables,
                    write_joints=write_joints,
                    write_particles=write_particles,
                    update_body_state=update_body_state,
                )
        self._step += 1

    @override
    def reset(
        self,
        state: State,
        world_mask: wp.array[wp.bool] | None = None,
        flags: StateFlags | int | None = None,
    ) -> None:
        """Reset joint state to model defaults and clear MuJoCo's internal buffers.

        MuJoCo carries solver state (acceleration warm-start, actuator
        activations) and applied-force inputs across :meth:`step` calls. After a
        divergence (e.g. NaNs), these buffers can poison the next step even once
        the joint state has been reset, because :meth:`step` warm-starts from
        them. This method therefore always zeros, per world, ``qacc_warmstart``,
        ``qfrc_applied``, ``xfrc_applied``, ``act`` and ``ctrl``, apart from the
        :attr:`~newton.Model.body_gravity_scale` force in ``xfrc_applied``. (``qacc`` is
        left alone: the solver overwrites it from ``qacc_warmstart`` at the start
        of every step.)

        In addition, the requested entries of the Newton :class:`~newton.State`
        are reset to the model defaults (``model.joint_q`` / ``model.joint_qd``)
        for the selected worlds, controlled by *flags*:

        * :attr:`~newton.StateFlags.JOINT_Q` resets ``state.joint_q``.
        * :attr:`~newton.StateFlags.JOINT_QD` resets ``state.joint_qd``.
        * :attr:`~newton.StateFlags.PARTICLE_Q` / :attr:`~newton.StateFlags.PARTICLE_QD`
          reset ``state.particle_q`` / ``state.particle_qd`` of particles simulated as flexes.

        Because MuJoCo is a reduced-coordinate solver, ``state.body_q`` /
        ``state.body_qd`` are derived from the joint coordinates by forward
        kinematics on the next :meth:`step`; the corresponding
        :attr:`~newton.StateFlags.BODY_Q` / :attr:`~newton.StateFlags.BODY_QD`
        flags are not actionable here and are ignored.

        ``qpos`` / ``qvel`` are normally synced from the reset ``state`` at the
        start of the next :meth:`step`. When the deprecated ``update_data_interval``
        is not 1, that per-step sync is disabled or sparse, so the reset joint
        coordinates are pushed into ``qpos`` / ``qvel`` immediately for the
        selected worlds.
        When sleeping is enabled, reset synchronizes immediately, rebuilds
        MuJoCo Warp's cached position- and velocity-dependent data, and restores
        the initial sleep state in the selected worlds.

        Args:
            state: The simulation state to reset (modified in place).
            world_mask: Optional boolean mask of shape ``(world_count + 1,)``
                selecting which worlds to reset. The final entry represents
                global world ``-1`` and is a no-op because MuJoCo does not
                support global dynamic objects. If ``None``, all worlds are
                reset.
            flags: Optional :class:`~newton.StateFlags` bitmask controlling which
                joint-state quantities are reset. If ``None``, all are reset.
                The internal MuJoCo buffers are always cleared regardless.
        """
        if state is None:
            raise ValueError("'state' argument is required.")

        world_mask = self._normalize_reset_world_mask(world_mask)
        world_count = self.model.world_count
        native_template_world_selected = not self.use_mujoco_cpu or world_mask is None or bool(world_mask.numpy()[0])

        # Reset joint coordinates/velocities to model defaults for the selected
        # worlds. body_q/body_qd are FK outputs and intentionally not touched.
        flags_value = int(StateFlags.ALL if flags is None else flags)
        reset_q = bool(flags_value & StateFlags.JOINT_Q) and state.joint_q is not None
        reset_qd = bool(flags_value & StateFlags.JOINT_QD) and state.joint_qd is not None
        particles = self._particle_qpos_adr.shape[0]
        reset_particle_q = bool(flags_value & StateFlags.PARTICLE_Q) and particles > 0
        reset_particle_qd = bool(flags_value & StateFlags.PARTICLE_QD) and particles > 0
        if reset_particle_q or reset_particle_qd:
            wp.launch(
                reset_particle_state_kernel,
                dim=(world_count, particles),
                inputs=[
                    world_mask,
                    self._particle_qpos_adr,
                    self._particle_pinned_body,
                    self.model.particle_q,
                    self.model.particle_qd,
                    state.particle_q if reset_particle_q else None,
                    state.particle_qd if reset_particle_qd else None,
                ],
                device=self.model.device,
            )
        if reset_q or reset_qd or reset_particle_q or reset_particle_qd:
            coords_per_world = self.model.joint_coord_count // world_count
            dofs_per_world = self.model.joint_dof_count // world_count
            joint_dim = max(coords_per_world if reset_q else 0, dofs_per_world if reset_qd else 0)
            if joint_dim > 0:
                wp.launch(
                    reset_joint_state_kernel,
                    dim=(world_count, joint_dim),
                    inputs=[
                        world_mask,
                        coords_per_world,
                        dofs_per_world,
                        self.model.joint_q,
                        self.model.joint_qd,
                        state.joint_q if reset_q else None,
                        state.joint_qd if reset_qd else None,
                    ],
                    device=self.model.device,
                )
            # Without sleeping, the default update interval propagates the
            # reset on the next step. Otherwise push it now so it is not
            # lost before the next sync. The sleeping path synchronizes
            # below before rebuilding its cached data.
            if self._update_data_interval != 1 and not self.enable_sleeping:
                data = self.mj_data if self.use_mujoco_cpu else self.mjw_data
                if data is not None and native_template_world_selected:
                    self._update_mjc_data(data, self.model, state, world_mask=world_mask)

        # Clear the internal buffers that persist between steps.
        if self.use_mujoco_cpu:
            d = self.mj_data
            if d is None:
                return
            # Native MuJoCo owns one template-world MjData instance even when
            # separate_worlds=True was requested for a multi-world Newton
            # model. Its persistent buffers therefore belong to local world 0.
            if not native_template_world_selected:
                return
            # Single MjData instance: clear the whole buffers (no per-world mask).
            d.qacc_warmstart[:] = 0.0
            d.qfrc_applied[:] = 0.0
            d.ctrl[:] = 0.0
            d.act[:] = 0.0
            d.xfrc_applied[:] = 0.0
            self._update_xfrc_gravity_correction(replace=True)
            return

        d = self.mjw_data
        if d is None:
            return

        buffers = (d.qacc_warmstart, d.qfrc_applied, d.ctrl, d.act, d.xfrc_applied)
        buffer_dim = max(buffer.shape[1] for buffer in buffers)
        wp.launch(
            reset_world_buffers_kernel,
            dim=(d.nworld, buffer_dim),
            inputs=[world_mask, *buffers, self._held_target_q, self._held_target_qd],
            device=self.model.device,
        )
        self._update_xfrc_gravity_correction(world_mask, replace=True)
        if self.enable_sleeping:
            self._update_mjc_data(d, self.model, state, world_mask=world_mask)
            self._wake_sleeping_worlds(world_mask, clear_overflow=True)
            # Sleeping trees retain derived state, so rebuild it at the reset
            # coordinates before restoring the initial sleep bookkeeping.
            with wp.ScopedDevice(self.model.device), self._scoped_mujoco_warp_execution():
                self._mujoco_warp.fwd_position(self.mjw_model, d, factorize=False)
                self._mujoco_warp.fwd_velocity(self.mjw_model, d)
            self._restore_initial_sleeping_state(world_mask, clear_overflow=True)

    def _capture_initial_sleeping_state(self) -> None:
        """Capture the template world's initial sleep bookkeeping."""
        if not self.enable_sleeping or self.mjw_data is None:
            return

        d = self.mjw_data
        device = self.model.device
        self._initial_tree_asleep = wp.array(
            d.tree_asleep.numpy()[0].copy(),
            dtype=wp.int32,
            device=device,
        )
        self._initial_tree_awake = wp.array(
            d.tree_awake.numpy()[0].copy(),
            dtype=wp.int32,
            device=device,
        )
        self._initial_body_awake = wp.array(
            d.body_awake.numpy()[0].copy(),
            dtype=wp.int32,
            device=device,
        )
        self._initial_body_awake_ind = wp.array(
            d.body_awake_ind.numpy()[0].copy(),
            dtype=wp.int32,
            device=device,
        )
        self._initial_dof_awake_ind = wp.array(
            d.dof_awake_ind.numpy()[0].copy(),
            dtype=wp.int32,
            device=device,
        )
        self._initial_ntree_awake = int(d.ntree_awake.numpy()[0])
        self._initial_nbody_awake = int(d.nbody_awake.numpy()[0])
        self._initial_nv_awake = int(d.nv_awake.numpy()[0])

    def _restore_initial_sleeping_state(
        self,
        world_mask: wp.array[wp.bool] | None = None,
        *,
        clear_overflow: bool = False,
    ) -> None:
        """Restore the initial sleep state in selected MuJoCo Warp worlds."""
        if not self.enable_sleeping or self.mjw_data is None:
            return
        if self._initial_tree_asleep is None:
            raise RuntimeError("Initial MuJoCo Warp sleep state was not captured.")

        m = self.mjw_model
        d = self.mjw_data
        sleep_dim = max(m.nv, m.nbody, m.ntree)
        if sleep_dim == 0:
            return
        wp.launch(
            restore_sleeping_state_kernel,
            dim=(d.nworld, sleep_dim),
            inputs=[
                world_mask,
                int(clear_overflow),
                m.nv,
                m.nbody,
                m.ntree,
                self._initial_ntree_awake,
                self._initial_nbody_awake,
                self._initial_nv_awake,
                self._initial_tree_asleep,
                self._initial_tree_awake,
                self._initial_body_awake,
                self._initial_body_awake_ind,
                self._initial_dof_awake_ind,
                d.tree_asleep,
                d.tree_awake,
                d.body_awake,
                d.body_awake_ind,
                d.dof_awake_ind,
                d.ntree_awake,
                d.nbody_awake,
                d.nv_awake,
                d.overflow,
            ],
            device=self.model.device,
        )

    def _wake_sleeping_worlds(
        self,
        world_mask: wp.array[wp.bool] | None = None,
        *,
        clear_overflow: bool = False,
    ) -> None:
        """Wake all dynamic trees in the selected MuJoCo Warp worlds."""
        if not self.enable_sleeping or self.mjw_data is None:
            return

        m = self.mjw_model
        d = self.mjw_data
        sleep_dim = max(m.nv, m.nbody, m.ntree)
        if sleep_dim == 0:
            return
        wp.launch(
            reset_sleeping_state_kernel,
            dim=(d.nworld, sleep_dim),
            inputs=[
                world_mask,
                int(clear_overflow),
                m.nv,
                m.nbody,
                m.ntree,
                self._sleep_awake_value,
                int(self._mujoco.mjtSleepState.mjS_STATIC),
                int(self._mujoco.mjtSleepState.mjS_AWAKE),
                m.body_rootid,
                m.body_mocapid,
                m.body_treeid,
                d.tree_asleep,
                d.tree_awake,
                d.body_awake,
                d.body_awake_ind,
                d.dof_awake_ind,
                d.ntree_awake,
                d.nbody_awake,
                d.nv_awake,
                d.overflow,
            ],
            device=self.model.device,
        )

    def _update_rne_postconstraint(self, observables: SolverBase.Observables | None = None):
        """Run the post-constraint RNE pass only on steps whose observables need it."""
        # Required for cacc and cfrc_int. Unlike sensor_rne_postconstraint,
        # this option also runs when sensors are disabled.
        self.mjw_model.opt.run_rne_postconstraint = observables is not None and (
            observables.is_requested(SolverBase.ObservableKind.BODY_QDD)
            or observables.is_requested(SolverBase.ObservableKind.BODY_PARENT_F)
        )

    def _init_hydroelastic_patch_response(self, map_size: int):
        """Allocate the contact row state of the hydroelastic patch response if the model selects it.

        Args:
            map_size: Capacity of the contact map, in input contact rows.
        """
        solref_mode = getattr(getattr(self.model, "mujoco", None), "solref_mode", None)
        if solref_mode is None:
            return
        required_flags = ShapeFlags.HYDROELASTIC | ShapeFlags.COLLIDE_SHAPES
        enabled = ((self.model.shape_flags.numpy() & required_flags) == required_flags) & (
            solref_mode.numpy() == SOLREF_MODE_FORCE_SPACE
        )
        if np.count_nonzero(enabled) < 2:
            return
        opt = self.mjw_model.opt
        integrator = self._mujoco.mjtIntegrator
        supported = (
            integrator.mjINT_EULER,
            integrator.mjINT_IMPLICIT,
            integrator.mjINT_IMPLICITFAST,
            integrator.mjINT_DISCRETE,
        )
        if opt.cone != self._mujoco.mjtCone.mjCONE_ELLIPTIC or opt.integrator not in supported:
            warnings.warn(
                "Hydroelastic shapes select force-space mode, but the hydroelastic patch response requires "
                "cone='elliptic' and Euler, implicit, implicitfast, or discrete integration. "
                "Using the existing contact response.",
                NewtonWarning,
                stacklevel=3,
            )
            return
        self._hydroelastic_shape_enabled = wp.array(enabled, dtype=bool, device=self.device)
        # Whether each input row of the converted contact set is a pressure contact.
        self._hydroelastic_pressure = wp.zeros(map_size, dtype=bool, device=self.device)
        self._converted_contact_set = wp.zeros(1, dtype=ConvertedContactSet, device=self.device)

    def _invalidate_contact_fast_path(self):
        """Force the next contact conversion to take the full path.

        Called when cached MJWarp contact fields (friction, solref, solimp,
        etc.) may be stale — e.g. after :meth:`notify_model_changed` updates
        geom or body properties, or when the bound Contacts instance changes
        (which would make cached ``tid`` values refer to a different input
        buffer).
        """
        self._last_contact_generation.fill_(_GENERATION_SENTINEL)
        self._last_nacon_count.zero_()

    @override
    def coupling_eval_gravity_acceleration(
        self,
        out_body_acceleration: wp.array[wp.vec3] | None,
        out_particle_acceleration: wp.array[wp.vec3] | None,
    ) -> None:
        """Evaluate MuJoCo's internally applied gravity acceleration for coupling.

        A body's acceleration is ``s * (1 - gravcomp) * g`` with its
        :attr:`~newton.Model.body_gravity_scale` ``s``, or ``s * g`` when the ``spring`` and ``damper``
        flags are both disabled, since MuJoCo then skips gravity compensation. It is zero when MuJoCo gravity is
        disabled. When actuator gravity compensation saturates an actuator's force limit, this overstates the
        compensation MuJoCo applies.
        """
        if out_particle_acceleration is not None:
            super().coupling_eval_gravity_acceleration(None, out_particle_acceleration)

        if out_body_acceleration is None or out_body_acceleration.shape[0] == 0:
            return

        body_gravcomp = getattr(self.mjw_model, "body_gravcomp", None) if self.mjw_model is not None else None
        if body_gravcomp is None or self.mjc_body_to_newton is None or self.model.body_world is None:
            super().coupling_eval_gravity_acceleration(out_body_acceleration, None)
            return

        disable = self._mujoco.mjtDisableBit
        disableflags = self.mj_model.opt.disableflags if self.use_mujoco_cpu else self.mjw_model.opt.disableflags
        # MuJoCo computes gravcomp in its passive pass, which it skips with springs and dampers both disabled.
        passive_off = int(disable.mjDSBL_SPRING | disable.mjDSBL_DAMPER)
        wp.launch(
            eval_mujoco_coupling_gravity_acceleration_kernel,
            dim=out_body_acceleration.shape[0],
            inputs=[
                self.model.gravity,
                self.model.body_world,
                self.model.body_gravity_scale,
                self.mjc_body_to_newton,
                body_gravcomp,
                self._option_world,
                int(not disableflags & disable.mjDSBL_GRAVITY),
                int(disableflags & passive_off != passive_off),
            ],
            outputs=[out_body_acceleration],
            device=self.model.device,
        )

    @override
    def coupling_eval_effective_mass(
        self,
        endpoint_kind: wp.array[int],
        endpoint_index: wp.array[int],
        endpoint_local_pos: wp.array[wp.vec3],
        out: wp.array[float],
    ) -> None:
        """Evaluate MuJoCo articulated effective masses for coupling endpoints."""
        if (
            self.mjw_model is None
            or self.mjc_body_to_newton is None
            or self.model.body_world is None
            or self.model.body_mass is None
            or self.model.particle_mass is None
        ):
            super().coupling_eval_effective_mass(endpoint_kind, endpoint_index, endpoint_local_pos, out)
            return

        wp.launch(
            eval_mujoco_coupling_effective_mass_kernel,
            dim=out.shape[0],
            inputs=[
                endpoint_kind,
                endpoint_index,
                endpoint_local_pos,
                int(CouplingEndpointKind.BODY),
                int(CouplingEndpointKind.PARTICLE),
                self.model.body_mass,
                self.model.particle_mass,
                self.model.body_world,
                self.mjc_body_to_newton,
                self.mjw_model.body_invweight0,
            ],
            outputs=[out],
            device=self.model.device,
        )

    @override
    def coupling_eval_effective_mass_block(
        self,
        endpoint_kind: wp.array[int],
        endpoint_index: wp.array[int],
        endpoint_local_pos: wp.array[wp.vec3],
        out_mass: wp.array[float],
        out_inertia: wp.array[wp.mat33] | None = None,
    ) -> None:
        """Evaluate MuJoCo articulated effective mass and inertia blocks."""
        if out_inertia is None:
            self.coupling_eval_effective_mass(endpoint_kind, endpoint_index, endpoint_local_pos, out_mass)
            return

        if (
            self.mjw_model is None
            or self.mjc_body_to_newton is None
            or self.model.body_world is None
            or self.model.body_mass is None
            or self.model.body_inertia is None
            or self.model.particle_mass is None
        ):
            super().coupling_eval_effective_mass_block(
                endpoint_kind,
                endpoint_index,
                endpoint_local_pos,
                out_mass,
                out_inertia,
            )
            return

        wp.launch(
            eval_mujoco_coupling_effective_mass_block_kernel,
            dim=out_mass.shape[0],
            inputs=[
                endpoint_kind,
                endpoint_index,
                endpoint_local_pos,
                int(CouplingEndpointKind.BODY),
                int(CouplingEndpointKind.PARTICLE),
                self.model.body_mass,
                self.model.body_inertia,
                self.model.particle_mass,
                self.model.body_world,
                self.mjc_body_to_newton,
                self.mjw_model.body_invweight0,
            ],
            outputs=[out_mass, out_inertia],
            device=self.model.device,
        )

    def _validate_newton_contacts(self, contacts: Contacts | None):
        if contacts is None:
            raise ValueError(
                "contacts is required when use_mujoco_contacts=False "
                "(MuJoCo Warp does not run its own collision detection)."
            )
        naconmax = self.mjw_data.naconmax
        # rigid_contact_max and naconmax are independent buffer capacities and
        # routinely disagree without any contacts being dropped, so only
        # strict_capacity raises on a mismatch; it does not warn by default.
        if self._strict_capacity and contacts.rigid_contact_max > naconmax:
            raise RuntimeError(
                f"contacts.rigid_contact_max ({contacts.rigid_contact_max}) exceeds "
                f"nconmax ({naconmax}); contacts beyond the cap will be dropped if more "
                f"than {naconmax} contacts are actually generated. "
                f"Pass nconmax>={contacts.rigid_contact_max} to SolverMuJoCo to size for the worst case."
            )

    def _convert_contacts_to_mjwarp(self, model: Model, state_in: State, contacts: Contacts):
        if self._use_speculative_contacts:
            # The conversion fast path reuses material properties. Restore
            # them before conversion, retaining dim=1 until contact forces
            # from the preceding step have been consumed.
            contact = self.mjw_data.contact
            wp.launch(
                speculative.restore_contact_properties,
                dim=min(self._speculative_clearance.shape[0], self.mjw_data.naconmax),
                inputs=[
                    self._speculative_clearance,
                    self._speculative_dim,
                    self._speculative_solref,
                    self._speculative_solimp,
                    contact.dim,
                    contact.solref,
                    contact.solimp,
                ],
                device=self.device,
            )
            if self._speculative_clearance.shape[0] != self.mjw_data.naconmax:
                self._allocate_speculative_contact_buffers()
        naconmax = self.mjw_data.naconmax
        recovery_contacts = contacts._mesh_recovery_contacts
        compact_stale = self._compact_stale_contacts or recovery_contacts is not None
        # A stale row can precede an eligible row beyond the solver's capacity.
        launch_dim = contacts.rigid_contact_max if compact_stale else min(contacts.rigid_contact_max, naconmax)
        if launch_dim > self._contact_tid_to_cid.shape[0]:
            if model.device.is_capturing:
                raise RuntimeError("Run an eager solver step with the larger contact buffer before CUDA graph capture.")
            self._contact_tid_to_cid = wp.empty(launch_dim, dtype=wp.int32, device=model.device)
            self._contact_unlimited_solref = wp.zeros(launch_dim, dtype=wp.vec2, device=model.device)
            if self._hydroelastic_pressure is not None:
                # Convert the contact set as a new one, which classifies its rows again.
                self._hydroelastic_pressure = wp.zeros(launch_dim, dtype=bool, device=model.device)
                self._converted_contact_set.zero_()
        # Small blocks distribute short contact lists across more SMs. For
        # large capacities, retain the default block size to avoid excessive
        # scheduling work when most reserved contact slots are empty. Limit
        # small-block grids to eight blocks per SM.
        block_dim = 32 if model.device.is_cuda and launch_dim <= model.device.sm_count * 256 else 256

        # Invalidate the cached tid_to_cid mapping whenever any of the
        # invariants it depends on change.
        #
        #  - Contacts identity: keyed on id(contacts.contact_generation), the
        #    inner per-Contacts device array.  Empirically, keying on the outer
        #    id(contacts) wrapper produces broken binaries in dexsuite training
        #    (root cause unclear; the inner array's id is what works).
        #  - rigid_contact_max: changes the meaning of tid indices.
        contacts_id = id(contacts.contact_generation)
        if self._last_contacts_id != contacts_id or self._last_rigid_contact_max != contacts.rigid_contact_max:
            self._invalidate_contact_fast_path()
            self._last_contacts_id = contacts_id
            self._last_rigid_contact_max = contacts.rigid_contact_max

        bodies_per_world = self.model.body_count // self.model.world_count
        mujoco_attrs = getattr(model, "mujoco", None)
        shape_mjc_solref_mode = getattr(mujoco_attrs, "solref_mode", None) if mujoco_attrs is not None else None
        recovery = recovery_contacts or self._empty_mesh_recovery
        is_discrete = self.mjw_model.opt.integrator == self._mujoco.mjtIntegrator.mjINT_DISCRETE
        # MuJoCo Warp applies contact.surfacevel only with this flag.
        self.mjw_model.flg_surfacevel = (
            contacts.rigid_contact_surface_velocity is not None or self._mocap_twist is not None
        )
        wp.launch(
            convert_newton_contacts_to_mjwarp_kernel,
            dim=(launch_dim,),
            inputs=[
                state_in.body_q,
                model.shape_body,
                model.shape_type,
                model.body_flags,
                self.mjw_model.geom_bodyid,
                self.mjw_model.body_weldid,
                self.mjw_model.body_dofnum,
                self.mjw_model.body_invweight0,
                self.mjw_model.geom_condim,
                self.mjw_model.geom_priority,
                self.mjw_model.geom_solref,
                self.mjw_model.geom_solimp,
                self.mjw_model.geom_friction,
                self.mjw_model.geom_margin,
                self.mjw_model.geom_gap,
                self.mjw_model.nxn_pairid if self.mjw_model.npair else None,
                self.mjw_model.pair_dim,
                self.mjw_model.pair_solref,
                self.mjw_model.pair_solreffriction,
                self.mjw_model.pair_solimp,
                self.mjw_model.pair_margin,
                self.mjw_model.pair_friction,
                # Newton shape-material force-space inputs (issue #2009)
                model.shape_material_ke,
                model.shape_material_kd,
                shape_mjc_solref_mode,
                model.shape_material_friction_mode,
                # Newton contacts
                contacts.rigid_contact_count,
                contacts.rigid_contact_shape0,
                contacts.rigid_contact_shape1,
                contacts.rigid_contact_point0,
                contacts.rigid_contact_point1,
                contacts.rigid_contact_normal,
                contacts.rigid_contact_offset0,
                contacts.rigid_contact_offset1,
                contacts.rigid_contact_margin0,
                contacts.rigid_contact_margin1,
                contacts.rigid_contact_stiffness,
                contacts.rigid_contact_damping,
                contacts.rigid_contact_friction,
                contacts.rigid_contact_surface_velocity,
                model.shape_margin,
                model.shape_material_kf,
                self.mjw_model.opt.impratio_invsqrt,
                self.mjw_model.opt.cone == self._mujoco.mjtCone.mjCONE_ELLIPTIC,
                bodies_per_world,
                self.newton_shape_to_mjc_geom,
                # Mujoco warp contacts
                self.mjw_data.naconmax,
                self._contact_count,
                self.mjw_data.contact.dist,
                self.mjw_data.contact.pos,
                self.mjw_data.contact.frame,
                self.mjw_data.contact.includemargin,
                self.mjw_data.contact.friction,
                self.mjw_data.contact.solref,
                self.mjw_data.contact.solreffriction,
                self.mjw_data.contact.solimp,
                self.mjw_data.contact.dim,
                self.mjw_data.contact.geom,
                self.mjw_data.contact.efc_address,
                self.mjw_data.contact.worldid,
                self.mjw_data.contact.type,
                self._constraint_contact_type,
                self.mjw_data.contact.surfacevel,
                self.mjw_model.body_rootid,
                self.mjw_model.body_mocapid,
                self.mjw_data.mocap_pos,
                self._mocap_twist,
                # Fast-path generation tracking
                contacts.contact_generation,
                self._last_contact_generation,
                self._contact_tid_to_cid,
                self._contact_unlimited_solref,
                contacts_id,
                self._converted_contact_set,
                self._hydroelastic_shape_enabled,
                self._hydroelastic_pressure,
                is_discrete,
                recovery,
                self.mjw_model.opt.timestep,
                not is_discrete and not self.mjw_model.opt.disableflags & self._mujoco.mjtDisableBit.mjDSBL_REFSAFE,
                compact_stale,
            ],
            device=model.device,
            block_dim=block_dim,
        )

        # Runs as a separate dim=1 kernel AFTER the main kernel completes so that:
        #  - the compacted count is complete before publishing it and resetting
        #    the scratch counter, avoiding a separate pre-conversion memset
        #  - last_contact_generation is only updated after ALL threads in the
        #    main kernel have read it (avoids a cross-block race)
        wp.launch(
            _sync_nacon_count,
            dim=1,
            inputs=[
                self.mjw_data.nacon,
                self._contact_count,
                self.mjw_data.ncollision,
                self._last_nacon_count,
                contacts.contact_generation,
                self._last_contact_generation,
                contacts_id,
                self._converted_contact_set,
                self.mjw_model.opt.timestep,
                recovery,
                compact_stale,
                naconmax,
            ],
            device=model.device,
        )

    def _refit_body_bvh_to_inertial_frame(self) -> None:
        """Re-express the compiled midphase boxes in the current inertial frames, which ``mj_collideTree`` assumes."""
        if self._canonical_bvh_aabb is None:
            return
        mujoco, m = self._mujoco, self.mj_model
        inv_iquat, dquat, rot, offset = np.empty(4), np.empty(4), np.empty(9), np.empty(3)
        for body in np.flatnonzero(m.body_bvhnum):
            mujoco.mju_negQuat(inv_iquat, m.body_iquat[body])
            mujoco.mju_mulQuat(dquat, inv_iquat, self._canonical_body_iquat[body])
            mujoco.mju_quat2Mat(rot, dquat)
            mujoco.mju_rotVecQuat(offset, self._canonical_body_ipos[body] - m.body_ipos[body], inv_iquat)
            r = rot.reshape(3, 3)
            adr, num = m.body_bvhadr[body], m.body_bvhnum[body]
            aabb = self._canonical_bvh_aabb[adr : adr + num]
            # Rotated boxes grow into their enclosing AABB, so always start from the compiled ones.
            m.bvh_aabb[adr : adr + num] = np.hstack((aabb[:, :3] @ r.T + offset, aabb[:, 3:] @ np.abs(r).T))

    @override
    def notify_model_changed(self, flags: ModelFlags | int) -> None:
        if self.use_mujoco_cpu:
            self._notify_model_changed(flags)
        else:
            with self._scoped_mujoco_warp_execution():
                self._notify_model_changed(flags)

    @override
    def _non_graphable_model_flags(self) -> int:
        # The MuJoCo Warp path skips its host-side validation while capturing. Recomputing constants
        # allocates from the memory pool, as step() does. The CPU backend mirrors into mj_model.
        return ~0 if self.use_mujoco_cpu else 0

    def _notify_model_changed(self, flags: ModelFlags | int) -> None:
        need_const_fixed = False
        need_const_0 = False
        update_force = bool(flags & (ModelFlags.JOINT_DOF_PROPERTIES | ModelFlags.JOINT_DOF_FORCE_PROPERTIES))
        update_inertia = bool(flags & (ModelFlags.JOINT_DOF_PROPERTIES | ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES))
        update_configuration = bool(
            flags & (ModelFlags.JOINT_DOF_PROPERTIES | ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES)
        )

        if flags & ModelFlags.SHAPE_PROPERTIES:
            self._validate_compiled_mesh_scales()

        if flags & ModelFlags.BODY_INERTIAL_PROPERTIES:
            self._update_model_inertial_properties()
            # set_const_fixed / set_const_0 (called below) recompute MuJoCo
            # constants that feed into contact solver parameters (invweight0,
            # subtreemass, etc.).  Cached MJWarp contact fields written by
            # the fast path are derived from those constants, so invalidate
            # to force a full re-pack on the next contact conversion.
            self._invalidate_contact_fast_path()
            need_const_fixed = True
            need_const_0 = True
        elif flags & ModelFlags.MODEL_PROPERTIES:
            # mujoco:gravcomp compensates the scaled gravity.
            if self._update_body_gravcomp() and self.use_mujoco_cpu:
                self.mj_model.body_gravcomp[:] = self.mjw_model.body_gravcomp.numpy()[0]
                # mj_setConst recounts ngravcomp, and MuJoCo skips all gravcomp while that count is 0.
                need_const_0 = self.mj_model.ngravcomp == 0 and bool(np.any(self.mj_model.body_gravcomp > 0.0))
        if flags & ModelFlags.JOINT_PROPERTIES:
            self._update_joint_properties()
        if flags & ModelFlags.BODY_PROPERTIES:
            # Host checks compare against the last published flags; graph replays cannot warn or raise.
            previous_flags = None if self.model.device.is_capturing else self._notify_body_flags.numpy().copy()
            wp.copy(self._notify_body_flags, self.model.body_flags)
            self._update_kinematic_weld_active(previous_flags)
            if self._kinematic_weld_eq is not None:
                # Constraint regularization treats kinematic roots as locked.
                self._invalidate_contact_fast_path()
                need_const_0 = True
        if update_inertia:
            wp.copy(self._notify_joint_armature, self.model.joint_armature)
            self._update_dof_armature()
            self._invalidate_contact_fast_path()
            need_const_0 = True
        if update_configuration:
            self._update_joint_dof_configuration_properties()
            self._invalidate_contact_fast_path()
            need_const_0 = True
        if update_force:
            self._update_joint_dof_friction_damping_properties()
            self._publish_joint_limit_properties()
            self._update_joint_dof_force_properties()
            # Defer host validation during capture until the next eager solref update.
            self._raw_solreflimit_validated = False
        if flags & ModelFlags.SHAPE_PROPERTIES:
            self._update_geom_properties()
            if self.use_mujoco_cpu and self._wrap_geoms.size:
                # Other native geoms keep compiled values, such as a plane's display size.
                geoms = self._wrap_geoms
                for name in ("geom_pos", "geom_quat", "geom_size"):
                    getattr(self.mj_model, name)[geoms] = getattr(self.mjw_model, name)[0].numpy()[geoms]
                self.mj_model.geom_sameframe[geoms] = self._mujoco.mjtSameFrame.mjSAMEFRAME_NONE
            self._update_site_properties()
            self._update_pair_properties()
            self._update_derived_pair_properties()
            self._invalidate_contact_fast_path()
            if not self.use_mujoco_cpu:
                self._sync_static_geom_xposes()
                self._sync_site_xposes()
            if self._has_site_dependent_constants:
                need_const_0 = True
        if flags & ModelFlags.MODEL_PROPERTIES:
            self._update_model_properties()
            self._invalidate_contact_fast_path()
        if flags & (ModelFlags.MODEL_PROPERTIES | ModelFlags.BODY_INERTIAL_PROPERTIES | ModelFlags.BODY_PROPERTIES):
            self._update_xfrc_gravity_correction()
        if flags & ModelFlags.CONSTRAINT_PROPERTIES:
            self._update_eq_properties()
            self._update_mimic_eq_properties()
        if flags & ModelFlags.TENDON_PROPERTIES:
            self._update_tendon_properties()
            need_const_0 = True
        if flags & ModelFlags.ACTUATOR_PROPERTIES:
            self._update_actuator_properties()
            # Gear and actuator armature change the inverse weights behind cached contact gains.
            self._invalidate_contact_fast_path()
            need_const_0 = True

        has_any_connect = self.has_connect_constraints or self.has_jnt_connect_constraints
        update_connect_constraint_anchor_rel_xform_at_ref_pose = has_any_connect and bool(
            flags & ModelFlags.JOINT_PROPERTIES or update_configuration
        )
        update_connect_constraint_anchors = self.has_connect_constraints and bool(
            flags & ModelFlags.CONSTRAINT_PROPERTIES
        )

        # Force-only updates reuse the cached inverse weights. Inertial and
        # configuration changes refresh them before converting limit gains.
        need_solref_update = need_const_0 or update_force

        if self.use_mujoco_cpu:
            if flags & ModelFlags.BODY_INERTIAL_PROPERTIES:
                self.mj_model.body_ipos[:] = self.mjw_model.body_ipos.numpy()[0]
                self.mj_model.body_mass[:] = self.mjw_model.body_mass.numpy()[0]
                self.mj_model.body_gravcomp[:] = self.mjw_model.body_gravcomp.numpy()[0]
                # MJWarp re-diagonalizes the inertia, so its moments only hold in its own frame.
                self.mj_model.body_inertia[:] = self.mjw_model.body_inertia.numpy()[0]
                self.mj_model.body_iquat[:] = self.mjw_model.body_iquat.numpy()[0]
                self._refit_body_bvh_to_inertial_frame()
            if flags & ModelFlags.BODY_PROPERTIES and self._kinematic_weld_eq is not None:
                self.mj_data.eq_active[:] = self.mjw_data.eq_active.numpy()[0]
            if update_force and self.mjc_actuator_ctrl_source is not None:
                # Only joint-target rows are owned by the DOF force notification.
                joint_target = self.mjc_actuator_ctrl_source.numpy() == 0
                self.mj_model.actuator_gainprm[joint_target] = self.mjw_model.actuator_gainprm.numpy()[0, joint_target]
                self.mj_model.actuator_biasprm[joint_target] = self.mjw_model.actuator_biasprm.numpy()[0, joint_target]
                self.mj_model.actuator_forcerange[joint_target] = self.mjw_model.actuator_forcerange.numpy()[
                    0, joint_target
                ]
            if update_force:
                self.mj_model.dof_frictionloss[:] = self.mjw_model.dof_frictionloss.numpy()[0]
                self.mj_model.dof_damping[:] = self.mjw_model.dof_damping.numpy()[0]
                self.mj_model.dof_solimp[:] = self.mjw_model.dof_solimp.numpy()[0]
                self.mj_model.dof_solref[:] = self.mjw_model.dof_solref.numpy()[0]
            if update_configuration:
                self.mj_model.qpos0[:] = self.mjw_model.qpos0.numpy()[0]
                self.mj_model.jnt_range[:] = self.mjw_model.jnt_range.numpy()[0]
            if update_configuration or flags & ModelFlags.JOINT_PROPERTIES:
                self.mj_model.qpos_spring[:] = self.mjw_model.qpos_spring.numpy()[0]
            if update_force:
                self.mj_model.jnt_solimp[:] = self.mjw_model.jnt_solimp.numpy()[0]
                self.mj_model.jnt_stiffness[:] = self.mjw_model.jnt_stiffness.numpy()[0]
                self.mj_model.jnt_margin[:] = self.mjw_model.jnt_margin.numpy()[0]
                self.mj_model.jnt_range[:] = self.mjw_model.jnt_range.numpy()[0]
                self.mj_model.jnt_actfrcrange[:] = self.mjw_model.jnt_actfrcrange.numpy()[0]
            if flags & ModelFlags.ACTUATOR_PROPERTIES and self.mjc_actuator_ctrl_source is not None:
                self.mj_model.actuator_ctrlrange[:] = self.mjw_model.actuator_ctrlrange.numpy()[0]
                self.mj_model.actuator_forcerange[:] = self.mjw_model.actuator_forcerange.numpy()[0]
                # Joint-target gains are owned by the DOF force notification.
                ctrl_direct = self.mjc_actuator_ctrl_source.numpy() == SolverMuJoCo.CtrlSource.CTRL_DIRECT
                for name in (
                    "actuator_gainprm",
                    "actuator_biasprm",
                    "actuator_dynprm",
                    "actuator_actrange",
                    "actuator_gear",
                    "actuator_cranklength",
                ):
                    getattr(self.mj_model, name)[ctrl_direct] = getattr(self.mjw_model, name).numpy()[0, ctrl_direct]
            if need_const_fixed or need_const_0:
                self._set_const_0()
            # mj_setConst counts only positive gravcomp, so any later constant refresh drops a negative-only one.
            body_gravcomp = self.mj_model.body_gravcomp
            if np.any(body_gravcomp < 0.0) and not np.any(body_gravcomp > 0.0):
                raise NotImplementedError(
                    "Native MuJoCo skips negative gravcomp, as from a negative body_gravity_scale, unless a body has a positive one"
                )
            if need_solref_update:
                self._update_solref_from_invweight0()
            if need_const_0:
                self._update_tendon_limit_gains()
            # MuJoCo constant recomputation overwrites per-world CONNECT anchors, so restore them last.
            if (
                need_const_0
                or update_connect_constraint_anchor_rel_xform_at_ref_pose
                or update_connect_constraint_anchors
            ):
                self._notify_connect_constraints_changed(
                    update_connect_constraint_anchor_rel_xform_at_ref_pose,
                    bool(flags & ModelFlags.JOINT_PROPERTIES),
                )
            if flags & ModelFlags.CONSTRAINT_PROPERTIES:
                self._sync_equality_properties_to_mujoco_cpu()
            if need_const_0 or flags & ModelFlags.SHAPE_PROPERTIES:
                self._restore_native_data()

        else:
            if (
                need_const_fixed
                or need_const_0
                or need_solref_update
                or update_connect_constraint_anchor_rel_xform_at_ref_pose
                or update_connect_constraint_anchors
            ):
                with wp.ScopedDevice(self.model.device):
                    # Keep the compiled actuator_lengthrange: MuJoCo computes it by simulation at compile
                    # time, and mujoco_warp.set_length_range() would overwrite muscle ranges with limits * gear.
                    if need_const_fixed:
                        self._mujoco_warp.set_const(
                            self.mjw_model,
                            self.mjw_data,
                            groups=self._mujoco_warp.SetConstGroup.FIXED,
                            restore=False,
                        )
                    if need_const_0:
                        self._set_const_0()
                    if need_solref_update:
                        self._update_solref_from_invweight0()
                    if need_const_0:
                        self._update_tendon_limit_gains()
                    # MuJoCo constant recomputation overwrites per-world CONNECT anchors, so restore them last.
                    if (
                        need_const_0
                        or update_connect_constraint_anchor_rel_xform_at_ref_pose
                        or update_connect_constraint_anchors
                    ):
                        self._notify_connect_constraints_changed(
                            update_connect_constraint_anchor_rel_xform_at_ref_pose,
                            bool(flags & ModelFlags.JOINT_PROPERTIES),
                        )

            if flags and getattr(self, "enable_sleeping", False) and not getattr(self, "_initial_model_sync", False):
                # MuJoCo Warp cannot infer that Newton-side property updates
                # invalidate sleeping islands, so explicitly wake them.
                self._wake_sleeping_worlds()

    def _validate_compiled_mesh_scales(self) -> None:
        """Reject resizing compiled mesh assets, including tessellated cones, outside capture."""
        if not self._compiled_mesh_shape_indices.size:
            return

        # Host validation cannot be captured. Eager notifications still reject
        # resizing; callers must preserve mesh scales throughout graph replay.
        if self.model.device.is_capturing:
            return

        current = self.model.shape_scale.numpy()[self._compiled_mesh_shape_indices]
        changed = np.any(current != self._compiled_mesh_shape_scales, axis=1)
        if np.any(changed):
            changed_labels = [self.model.shape_label[i] for i in self._compiled_mesh_shape_indices[changed][:5]]
            if np.count_nonzero(changed) > len(changed_labels):
                changed_labels.append("...")
            raise ValueError(
                "SolverMuJoCo does not support changing shape_scale for mesh or cone shapes after construction. "
                f"Recreate the solver after resizing. Shapes: {changed_labels}."
            )

    def _sync_equality_properties_to_mujoco_cpu(self) -> None:
        """Mirror equality properties from MJWarp buffers to MuJoCo-C CPU buffers."""
        if self.mj_model.neq == 0:
            return

        self.mj_model.eq_data[:] = self.mjw_model.eq_data.numpy()[0]
        self.mj_model.eq_solref[:] = self.mjw_model.eq_solref.numpy()[0]
        self.mj_model.eq_solimp[:] = self.mjw_model.eq_solimp.numpy()[0]
        self.mj_data.eq_active[:] = self.mjw_data.eq_active.numpy()[0]

    def _sync_static_geom_xposes(self) -> None:
        """Refresh derived poses that MJWarp leaves fixed after data creation.

        MJWarp initializes geoms on bodies welded to the world from the single
        CPU template and skips them during forward kinematics. Newton's batched
        model can carry distinct per-world geometry transforms, so copy them to
        the corresponding derived data after shape properties change.
        """
        if self.mj_model.ngeom == 0:
            return
        wp.launch(
            sync_static_geom_xposes_kernel,
            dim=(self.mjw_data.nworld, self.mj_model.ngeom),
            inputs=[
                self.mjw_model.geom_bodyid,
                self.mjw_model.body_weldid,
                self.mjw_model.geom_pos,
                self.mjw_model.geom_quat,
                self.mjw_data.xpos,
                self.mjw_data.xquat,
            ],
            outputs=[
                self.mjw_data.geom_xpos,
                self.mjw_data.geom_xquat,
            ],
            device=self.model.device,
        )

    def _sync_site_xposes(self) -> None:
        """Refresh derived site poses after per-world model updates."""
        if self.mj_model.nsite == 0:
            return
        wp.launch(
            sync_site_xposes_kernel,
            dim=(self.mjw_data.nworld, self.mj_model.nsite),
            inputs=[
                self.mjw_model.site_bodyid,
                self.mjw_model.site_pos,
                self.mjw_model.site_quat,
                self.mjw_data.xpos,
                self.mjw_data.xquat,
            ],
            outputs=[
                self.mjw_data.site_xpos,
                self.mjw_data.site_xquat,
            ],
            device=self.model.device,
        )

    def _create_inverse_shape_mapping(self):
        """Create the Newton shape to MuJoCo geom mapping for external contacts."""
        nworld = self.mjc_geom_to_newton_shape.shape[0]
        ngeom = self.mjc_geom_to_newton_shape.shape[1]

        # Create the inverse mapping array
        self.newton_shape_to_mjc_geom = wp.full(self.model.shape_count, -1, dtype=wp.int32, device=self.model.device)

        # Launch kernel to populate the inverse mapping
        wp.launch(
            create_inverse_shape_mapping_kernel,
            dim=(nworld, ngeom),
            inputs=[
                self.mjc_geom_to_newton_shape,
            ],
            outputs=[
                self.newton_shape_to_mjc_geom,
            ],
            device=self.model.device,
        )

    @staticmethod
    def _data_is_mjwarp(data):
        # Check if the data is a mujoco_warp Data object
        return hasattr(data, "nworld")

    def _push_inputs_to_mjwarp(
        self,
        state: State,
        control: Control | None,
        dt: float,
        push_joints: bool,
        push_particles: bool,
        sync: bool,
        push_forces: bool,
        read_joints: bool,
        pass_through: State | None,
    ) -> None:
        """Do what ``_apply_mjc_control``, ``_update_mjc_data`` and the per-step resets do, in one launch.

        Sleeping and mocap geoms add launches that read what all threads of the push wrote. Kinematic joints pass
        through to ``pass_through``, a state the step doesn't pull the joint state into.
        """
        model, d = self.model, self.mjw_data
        if not ((control is not None and control.joint_f is not None) or state.body_f is not None):
            control = None
        nworld = d.nworld
        joints_per_world = model.joint_count // nworld
        nbody = self.mjc_body_to_newton.shape[1]
        nu = 0
        if self.mjc_actuator_ctrl_source is not None and self.mjc_actuator_to_newton_idx is not None:
            nu = self.mjc_actuator_ctrl_source.shape[0]
        mujoco_attrs = getattr(model, "mujoco", None)
        dof_ref = getattr(mujoco_attrs, "dof_ref", None) if mujoco_attrs is not None else None
        mujoco_ctrl_ns = getattr(control, "mujoco", None)
        mujoco_ctrl = getattr(mujoco_ctrl_ns, "ctrl", None) if mujoco_ctrl_ns is not None else None
        joint_f = control.joint_f if control is not None else None
        target_q = control.joint_target_q if control is not None else None
        target_qd = control.joint_target_qd if control is not None else None
        jnt_mocap = self._jnt_mocap
        joint_dof_dim = model.joint_dof_dim
        if joint_dof_dim.ndim != 2:
            # A model without joints has a 1D joint_dof_dim; the push still runs for its particles and bodies.
            joint_dof_dim = None
        nparticle = self._particle_qpos_adr.shape[0]
        particle_f = state.particle_f if nparticle else None
        writes_pose = push_joints or push_particles or (sync and (self._kinematic_possible or self._any_pinned))
        # Sleeping writes the pose into a staging buffer to wake the trees whose pose the push changed.
        qpos = d.qpos
        mocap_root_moved = None
        if self.enable_sleeping and writes_pose:
            qpos = self._sleep_qpos
            if not (push_joints and push_particles):
                wp.copy(qpos, d.qpos)
            mocap_root_moved = self._mocap_root_moved
            if mocap_root_moved is not None:
                mocap_root_moved.zero_()
        wp.launch(
            push_inputs_to_mjwarp_kernel,
            dim=(nworld, max(joints_per_world, nbody, nu, nparticle)),
            inputs=[
                state.joint_q,
                state.joint_qd,
                None,
                joints_per_world,
                model.joint_type,
                model.joint_q_start,
                model.joint_qd_start,
                joint_dof_dim,
                model.joint_child,
                model.joint_X_p,
                model.joint_X_c,
                model.joint_axis,
                model.body_com,
                dof_ref,
                self.mj_q_start,
                self.mj_qd_start,
                jnt_mocap,
                True,
                qpos,
                d.qvel,
                d.mocap_pos if jnt_mocap is not None else None,
                d.mocap_quat if jnt_mocap is not None else None,
                mocap_root_moved,
                self._mocap_twist,
                joint_f,
                model.body_flags,
                d.qfrc_applied,
                self.mjc_body_to_newton,
                state.body_f,
                model.body_mass,
                model.body_gravity_scale,
                model.gravity,
                self._option_world,
                int(not self.mjw_model.opt.disableflags & self._mujoco.mjtDisableBit.mjDSBL_GRAVITY),
                d.xfrc_applied,
                self.body_free_qd_start,
                self.mjc_actuator_ctrl_source,
                self.mjc_actuator_to_newton_idx,
                self.mjc_actuator_to_newton_actuator,
                self.mjc_actuator_to_newton_target_q_idx,
                self.mjc_actuator_to_target_q_axis_idx,
                self.mjc_actuator_to_newton_ball_jnt,
                target_q,
                target_qd,
                self.mjw_model.actuator_biasprm,
                self._held_target_q,
                self._held_target_qd,
                mujoco_ctrl,
                (target_q.shape[0] if target_q is not None else 0) // nworld,
                model.joint_coord_count // nworld,
                model.joint_dof_count // nworld,
                d.ctrl,
                nbody,
                nu,
                control is not None,
                control is not None or self._held_target_q is not None,
                joint_f is not None,
                dt,
                self.mjw_model.opt.timestep,
                d.overflow,
                push_joints,
                None if read_joints else d.qpos,
                state.particle_q,
                state.particle_qd,
                particle_f,
                self._particle_q0,
                self._particle_qpos_adr,
                self._particle_qvel_adr,
                self._particle_pinned_body,
                self.mjw_model.body_pos,
                push_particles,
                sync,
                self._kinematic_possible,
                push_forces,
                pass_through.joint_q if pass_through is not None else None,
                pass_through.joint_qd if pass_through is not None else None,
            ],
            device=model.device,
        )
        if self.enable_sleeping and writes_pose:
            self._apply_sleep_qpos()
            if mocap_root_moved is not None:
                self._wake_sleeping_worlds(mocap_root_moved)
        if self._mocap_geoms is not None:
            self._update_mocap_geom_surfacevel(d)

    def _apply_mjc_control(
        self,
        model: Model,
        state: State,
        control: Control | None,
        mj_data: MjWarpData | MjData,
        push_forces: bool = True,
    ):
        """Push control and applied forces; without ``push_forces``, MuJoCo keeps its applied forces."""
        # Without applied forces only xfrc_applied is written, to clear the previous step's forces.
        apply_control = (control is not None and control.joint_f is not None) or state.body_f is not None
        if not apply_control:
            control = None
        is_mjwarp = SolverMuJoCo._data_is_mjwarp(mj_data)
        single_world_template = False
        if is_mjwarp:
            ctrl = mj_data.ctrl
            qfrc = mj_data.qfrc_applied
            xfrc = mj_data.xfrc_applied
            nworld = mj_data.nworld
        else:
            single_world_template = self.mj_q_start.shape[0] < model.joint_count
            # Start from the current controls, which actuators without a Newton input keep, as on MuJoCo Warp.
            ctrl = wp.array(mj_data.ctrl[None], dtype=wp.float32, device=model.device)
            qfrc = wp.zeros((1, len(mj_data.qfrc_applied)), dtype=wp.float32, device=model.device)
            xfrc = wp.zeros((1, len(mj_data.xfrc_applied)), dtype=wp.spatial_vector, device=model.device)
            nworld = 1
        joints_per_world = (
            model.joint_count // model.world_count if single_world_template else model.joint_count // nworld
        )
        ball_only = False
        # Combined position-velocity actuators recompute their ctrl from held targets every step.
        apply_ctrl = control is not None or self._held_target_q is not None
        if apply_ctrl and self.mjc_actuator_ctrl_source is not None and self.mjc_actuator_to_newton_idx is not None:
            # Use instance arrays (built during MuJoCo model construction)
            nu = self.mjc_actuator_ctrl_source.shape[0]
            target_q = control.joint_target_q if control is not None else None
            target_qd = control.joint_target_qd if control is not None else None
            dofs_per_world = model.joint_dof_count // nworld if nworld > 0 else model.joint_dof_count
            target_q_total = target_q.shape[0] if target_q is not None else 0
            target_q_per_world = target_q_total // nworld if nworld > 0 else target_q_total
            coords_per_world = model.joint_coord_count // nworld if nworld > 0 else model.joint_coord_count

            # Get mujoco.ctrl (None if not available - won't be accessed if no CTRL_DIRECT actuators)
            mujoco_ctrl_ns = getattr(control, "mujoco", None)
            mujoco_ctrl = getattr(mujoco_ctrl_ns, "ctrl", None) if mujoco_ctrl_ns is not None else None

            mujoco_attrs = getattr(model, "mujoco", None)
            dof_ref = getattr(mujoco_attrs, "dof_ref", None) if mujoco_attrs is not None else None

            wp.launch(
                apply_mjc_control_kernel,
                dim=(nworld, nu),
                inputs=[
                    self.mjc_actuator_ctrl_source,
                    self.mjc_actuator_to_newton_idx,
                    self.mjc_actuator_to_newton_actuator,
                    self.mjc_actuator_to_newton_target_q_idx,
                    self.mjc_actuator_to_target_q_axis_idx,
                    self.mjc_actuator_to_newton_ball_jnt,
                    model.joint_X_c,
                    target_q,
                    target_qd,
                    self.mjw_model.actuator_biasprm,
                    self._held_target_q,
                    self._held_target_qd,
                    state.joint_q,
                    mujoco_ctrl,
                    dof_ref,
                    target_q_per_world,
                    coords_per_world,
                    dofs_per_world,
                    joints_per_world,
                    None,
                    self.mj_q_start,
                    model.joint_child,
                    model.body_flags,
                ],
                outputs=[
                    ctrl,
                ],
                device=model.device,
            )
        if control is not None:
            # A ball joint's force turns with the joint, so it is converted again even without push_forces.
            ball_only = not push_forces and self._has_ball and control.joint_f is not None
            if ball_only and not is_mjwarp:
                qfrc = wp.array(mj_data.qfrc_applied[None], dtype=wp.float32, device=model.device)
            if push_forces or ball_only:
                wp.launch(
                    apply_mjc_qfrc_kernel,
                    dim=(nworld, joints_per_world),
                    inputs=[
                        control.joint_f,
                        state.joint_q,
                        model.joint_type,
                        model.joint_child,
                        model.body_flags,
                        model.joint_q_start,
                        model.joint_qd_start,
                        model.joint_dof_dim,
                        model.joint_X_c,
                        joints_per_world,
                        self.mj_qd_start,
                        None,
                        self.mj_q_start,
                        ball_only,
                    ],
                    outputs=[
                        qfrc,
                    ],
                    device=model.device,
                )

        if push_forces:
            # Runs on every step that pushes forces, also without body forces: the free-joint kernel below adds to
            # xfrc_applied.
            nbody = self.mjc_body_to_newton.shape[1]
            disableflags = self.mj_model.opt.disableflags if self.use_mujoco_cpu else self.mjw_model.opt.disableflags
            wp.launch(
                apply_mjc_body_f_kernel,
                dim=(nworld, nbody),
                inputs=[
                    self.mjc_body_to_newton,
                    model.body_flags,
                    state.body_f,
                    model.body_mass,
                    model.body_gravity_scale,
                    model.gravity,
                    self._option_world,
                    int(not disableflags & self._mujoco.mjtDisableBit.mjDSBL_GRAVITY),
                ],
                outputs=[
                    xfrc,
                ],
                device=model.device,
            )
            if control is not None and control.joint_f is not None:
                # Free/DISTANCE joint forces are applied via xfrc_applied to preserve COM-wrench semantics.
                nbody = self.mjc_body_to_newton.shape[1]
                wp.launch(
                    apply_mjc_free_joint_f_to_body_f_kernel,
                    dim=(nworld, nbody),
                    inputs=[
                        self.mjc_body_to_newton,
                        model.body_flags,
                        self.body_free_qd_start,
                        control.joint_f,
                    ],
                    outputs=[
                        xfrc,
                    ],
                    device=model.device,
                )
            apply_particle_f = state.particle_f is not None and self._particle_qvel_adr.shape[0] > 0
            if apply_particle_f:
                wp.launch(
                    apply_mjc_particle_f_kernel,
                    dim=(nworld, self._particle_qvel_adr.shape[0]),
                    inputs=[state.particle_f, self._particle_qvel_adr],
                    outputs=[qfrc],
                    device=model.device,
                )
        if not is_mjwarp:
            if apply_ctrl:
                mj_data.ctrl[:] = ctrl.numpy().flatten()
            if push_forces:
                mj_data.xfrc_applied = xfrc.numpy()
                if apply_control or apply_particle_f:
                    mj_data.qfrc_applied[:] = qfrc.numpy()
            elif apply_control and ball_only:
                mj_data.qfrc_applied[:] = qfrc.numpy()

    def _update_mjc_data(
        self,
        mj_data: MjWarpData | MjData,
        model: Model,
        state: State | None = None,
        world_mask: wp.array[wp.bool] | None = None,
        write_state: bool = True,
    ):
        """Push Newton joint state to MuJoCo and pose the mocap roots driven by Newton joints.

        Args:
            write_state: If ``False``, only fixed-root mocap poses are written, as
                after a joint-frame notification.
        """
        is_mjwarp = SolverMuJoCo._data_is_mjwarp(mj_data)
        single_world_template = False
        if is_mjwarp:
            # we have an MjWarp Data object
            qpos = mj_data.qpos
            qvel = mj_data.qvel
            nworld = mj_data.nworld
        else:
            # we have an MjData object from Mujoco
            effective_coord_count = model.joint_coord_count - self._total_unmapped_joint_coords
            # Native MuJoCo holds only the template world when worlds are separate.
            single_world_template = self.mj_q_start.shape[0] < model.joint_count
            expected_qpos = (
                effective_coord_count // model.world_count if single_world_template else effective_coord_count
            )
            assert len(mj_data.qpos) >= expected_qpos, (
                f"MuJoCo qpos size ({len(mj_data.qpos)}) < expected joint coords ({expected_qpos})"
            )
            qpos = wp.empty((1, len(mj_data.qpos)), dtype=wp.float32, device=model.device)
            qvel = wp.empty((1, len(mj_data.qvel)), dtype=wp.float32, device=model.device)
            nworld = 1
        source = model if state is None else state
        joint_q = source.joint_q
        joint_qd = source.joint_qd
        joints_per_world = (
            model.joint_count // model.world_count if single_world_template else model.joint_count // nworld
        )
        mujoco_attrs = getattr(model, "mujoco", None)
        dof_ref = getattr(mujoco_attrs, "dof_ref", None) if mujoco_attrs is not None else None
        mjw_data = getattr(self, "mjw_data", None)
        jnt_mocap = self._jnt_mocap if mjw_data is not None else None
        sleep_redirect = is_mjwarp and self.enable_sleeping and write_state
        mocap_root_moved = self._mocap_root_moved if is_mjwarp and jnt_mocap is not None else None
        if mocap_root_moved is not None:
            mocap_root_moved.zero_()
        wp.launch(
            convert_warp_coords_to_mj_kernel,
            dim=(nworld, joints_per_world),
            inputs=[
                joint_q,
                joint_qd,
                world_mask,
                joints_per_world,
                model.joint_type,
                model.joint_q_start,
                model.joint_qd_start,
                model.joint_dof_dim,
                model.joint_child,
                model.joint_X_p,
                model.joint_X_c,
                model.joint_axis,
                model.body_com,
                dof_ref,
                self.mj_q_start,
                self.mj_qd_start,
                jnt_mocap,
                write_state,
            ],
            outputs=[
                self._sleep_qpos if sleep_redirect else qpos,
                qvel,
                mjw_data.mocap_pos if jnt_mocap is not None else None,
                mjw_data.mocap_quat if jnt_mocap is not None else None,
                mocap_root_moved,
                self._mocap_twist,
            ],
            device=model.device,
        )
        if mocap_root_moved is not None and not self._initial_model_sync:
            self._wake_sleeping_worlds(mocap_root_moved)

        if not is_mjwarp and jnt_mocap is not None:
            mj_data.mocap_pos[:] = mjw_data.mocap_pos.numpy()[0]
            mj_data.mocap_quat[:] = mjw_data.mocap_quat.numpy()[0]
        if self._mocap_geoms is not None:
            self._update_mocap_geom_surfacevel(mj_data)
        if write_state and self._particle_qpos_adr.shape[0]:
            if is_mjwarp:
                body_pos = self.mjw_model.body_pos
            else:
                body_pos = wp.array(self.mj_model.body_pos[None], dtype=wp.vec3, device=model.device)
            wp.launch(
                convert_warp_particles_to_mj_kernel,
                dim=(nworld, self._particle_qpos_adr.shape[0]),
                inputs=[
                    source.particle_q,
                    source.particle_qd,
                    world_mask,
                    self._particle_q0,
                    self._particle_qpos_adr,
                    self._particle_qvel_adr,
                    self._particle_pinned_body,
                ],
                outputs=[self._sleep_qpos if sleep_redirect else qpos, qvel, body_pos],
                device=model.device,
            )
            if not is_mjwarp:
                self.mj_model.body_pos[:] = body_pos.numpy()[0]
        if not write_state:
            return

        if sleep_redirect:
            self._apply_sleep_qpos(world_mask)

        if not is_mjwarp:
            mj_data.qpos[:] = qpos.numpy().flatten()[: len(mj_data.qpos)]
            mj_data.qvel[:] = qvel.numpy().flatten()[: len(mj_data.qvel)]

    def _update_mocap_geom_surfacevel(self, mj_data: MjWarpData | MjData):
        """Give MuJoCo's contacts the twist of the kinematic mocap roots that carry geoms."""
        is_mjwarp = SolverMuJoCo._data_is_mjwarp(mj_data)
        nworld = mj_data.nworld if is_mjwarp else 1
        mjw_data = self.mjw_data
        model = self.model
        m = self.mjw_model
        geom_pos, geom_quat = m.geom_pos, m.geom_quat
        if not is_mjwarp:
            # Native geoms keep their compiled frames.
            geom_pos = wp.array(self.mj_model.geom_pos[None], dtype=wp.vec3, device=model.device)
            geom_quat = wp.array(self.mj_model.geom_quat[None], dtype=wp.quat, device=model.device)
        wp.launch(
            update_mocap_geom_surfacevel_kernel,
            dim=(nworld, self._mocap_geoms.shape[0]),
            inputs=[
                self._mocap_geoms,
                m.geom_bodyid,
                m.body_parentid,
                m.body_mocapid,
                m.body_pos,
                m.body_quat,
                geom_pos,
                geom_quat,
                mjw_data.mocap_quat,
                self._mocap_twist,
            ],
            outputs=[m.geom_surfacevel],
            device=model.device,
        )
        if not is_mjwarp:
            self.mj_model.geom_surfacevel[:] = m.geom_surfacevel.numpy()[0]

    def _apply_sleep_qpos(self, world_mask: wp.array[wp.bool] | None = None):
        """Copy the staged pose into MuJoCo Warp and wake the trees whose pose it changes."""
        model = self.model
        qpos = self.mjw_data.qpos
        nworld = self.mjw_data.nworld
        self._sleep_tree_changed.zero_()
        wp.launch(
            copy_qpos_and_detect_tree_change_kernel,
            dim=qpos.shape,
            inputs=[self._sleep_qpos, world_mask, 1.0e-6, self._sleep_qpos_treeid],
            outputs=[qpos, self._sleep_tree_changed],
            device=model.device,
        )
        wp.launch(
            wake_changed_trees_kernel,
            dim=nworld,
            inputs=[
                self._sleep_tree_changed,
                self.mjw_model.ntree,
                self._sleep_awake_value,
            ],
            outputs=[self.mjw_data.tree_asleep],
            device=model.device,
        )

    def _step_mujoco_cpu_with_observables(self, state_out: State, observables: SolverBase.Observables | None):
        """Export MuJoCo CPU dynamics from the forward solve before integration."""
        mujoco, model, data = self._mujoco, self.mj_model, self.mj_data
        integrator = model.opt.integrator
        if integrator not in (
            mujoco.mjtIntegrator.mjINT_EULER,
            mujoco.mjtIntegrator.mjINT_RK4,
            mujoco.mjtIntegrator.mjINT_IMPLICIT,
            mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
        ):
            raise ValueError("MuJoCo CPU body observables require Euler, RK4, implicit, or implicitfast integration.")

        # Follow mj_step's checked forward/integrate pipeline, inserting the
        # export while qvel, cvel, cdof_dot, and the constraint solve agree.
        mujoco.mj_checkPos(model, data)
        mujoco.mj_checkVel(model, data)
        mujoco.mj_forward(model, data)
        mujoco.mj_checkAcc(model, data)
        if model.opt.enableflags & mujoco.mjtEnableBit.mjENBL_FWDINV:
            mujoco.mj_compareFwdInv(model, data)
        self._update_body_observables(self.model, state_out, data, observables)
        if observables is not None and observables.is_requested(SolverBase.ObservableKind.CONTACT_F):
            self._populate_contact_observables(observables.contacts, observables.contact_f, warning_stacklevel=6)

        if integrator == mujoco.mjtIntegrator.mjINT_EULER:
            mujoco.mj_Euler(model, data)
        elif integrator == mujoco.mjtIntegrator.mjINT_RK4:
            mujoco.mj_RungeKutta(model, data, 4)
        else:
            mujoco.mj_implicit(model, data)

    def _update_body_observables(
        self,
        model: Model,
        state: State,
        mj_data: MjWarpData | MjData,
        observables: SolverBase.Observables | None = None,
    ):
        """Export body diagnostics from a consistent MuJoCo dynamics snapshot."""
        is_mjwarp = SolverMuJoCo._data_is_mjwarp(mj_data)
        nworld = mj_data.nworld if is_mjwarp else 1
        # Update requested rigid-body observables.
        body_qdd = (
            observables.body_qdd
            if observables is not None and observables.is_requested(SolverBase.ObservableKind.BODY_QDD)
            else None
        )
        body_parent_f = (
            observables.body_parent_f
            if observables is not None and observables.is_requested(SolverBase.ObservableKind.BODY_PARENT_F)
            else None
        )
        if body_qdd is not None or body_parent_f is not None:
            # Launch over MuJoCo bodies
            nbody = self.mjc_body_to_newton.shape[1]
            if is_mjwarp:
                rne_inputs = [
                    self.mjw_model.body_rootid,
                    self.mjw_model.opt.gravity,
                    mj_data.xipos,
                    mj_data.subtree_com,
                    mj_data.cacc,
                    mj_data.cvel,
                    mj_data.cfrc_int,
                ]
            else:
                # Populate cacc and cfrc_int independently of MuJoCo sensors.
                self._mujoco.mj_rnePostConstraint(self.mj_model, mj_data)
                device = model.device
                rne_inputs = [
                    wp.array(self.mj_model.body_rootid, dtype=wp.int32, device=device),
                    wp.array([self.mj_model.opt.gravity], dtype=wp.vec3, device=device),
                    wp.array([mj_data.xipos], dtype=wp.vec3, device=device),
                    wp.array([mj_data.subtree_com], dtype=wp.vec3, device=device),
                    wp.array([mj_data.cacc], dtype=wp.spatial_vector, device=device),
                    wp.array([mj_data.cvel], dtype=wp.spatial_vector, device=device),
                    wp.array([mj_data.cfrc_int], dtype=wp.spatial_vector, device=device),
                ]
            wp.launch(
                convert_rigid_forces_from_mj_kernel,
                (nworld, nbody),
                inputs=[self.mjc_body_to_newton, *rne_inputs],
                outputs=[body_qdd, body_parent_f],
                device=model.device,
            )

    def _update_newton_state(
        self,
        model: Model,
        state: State,
        mj_data: MjWarpData | MjData,
        state_prev: State,
        observables: SolverBase.Observables | None = None,
        write_joints: bool = True,
        write_particles: bool = True,
        update_body_state: bool = True,
    ):
        """Update a Newton state from MuJoCo coordinates and kinematics.

        Args:
            model: Newton model that defines the joint and body layout.
            state: Output Newton state to populate from MuJoCo data.
            mj_data: MuJoCo runtime data source, either CPU `MjData` or Warp data.
            state_prev: Previous Newton state. Kinematic joint coordinates and
                velocities are copied from this state because MuJoCo does not
                independently integrate those DOFs.
            observables: Optional solver observable arrays to populate.
            write_joints: Whether to write the joint state; without it MuJoCo
                Warp's push passes the kinematic joints through.
            write_particles: Whether to write the particle state; without it
                only pinned particles are written.
            update_body_state: Whether to evaluate forward kinematics into
                ``state.body_q`` and ``state.body_qd``.
        """
        is_mjwarp = SolverMuJoCo._data_is_mjwarp(mj_data)
        single_world_template = False
        if is_mjwarp:
            # we have an MjWarp Data object
            qpos = mj_data.qpos
            qvel = mj_data.qvel
            nworld = mj_data.nworld
        else:
            # we have an MjData object from Mujoco
            single_world_template = self.mj_q_start.shape[0] < model.joint_count
            qpos = wp.array([mj_data.qpos], dtype=wp.float32, device=model.device)
            qvel = wp.array([mj_data.qvel], dtype=wp.float32, device=model.device)
            nworld = 1
        joints_per_world = (
            model.joint_count // model.world_count if single_world_template else model.joint_count // nworld
        )
        if (
            is_mjwarp
            and isinstance(observables, self.Observables)
            and observables.is_requested(self.ObservableKind.QACC_SMOOTH)
        ):
            # Convert with the input state before the readback below, which may overwrite it in place.
            wp.launch(
                convert_qacc_from_mj_kernel,
                dim=(nworld, joints_per_world),
                inputs=[
                    mj_data.qacc_smooth,
                    joints_per_world,
                    model.joint_type,
                    model.joint_q_start,
                    model.joint_qd_start,
                    model.joint_dof_dim,
                    model.joint_child,
                    model.joint_X_p,
                    model.joint_X_c,
                    model.body_com,
                    model.body_flags,
                    state_prev.joint_q,
                    state_prev.joint_qd,
                    self.mj_q_start,
                    self.mj_qd_start,
                ],
                outputs=[observables.qacc_smooth],
                device=model.device,
            )
        if write_joints:
            mujoco_attrs = getattr(model, "mujoco", None)
            dof_ref = getattr(mujoco_attrs, "dof_ref", None) if mujoco_attrs is not None else None
            wp.launch(
                convert_mj_coords_to_warp_kernel,
                dim=(nworld, joints_per_world),
                inputs=[
                    qpos,
                    qvel,
                    joints_per_world,
                    model.joint_type,
                    model.joint_q_start,
                    model.joint_qd_start,
                    model.joint_dof_dim,
                    model.joint_child,
                    model.joint_X_p,
                    model.joint_X_c,
                    model.body_com,
                    dof_ref,
                    model.body_flags,
                    state_prev.joint_q,
                    state_prev.joint_qd,
                    self.mj_q_start,
                    self.mj_qd_start,
                ],
                outputs=[state.joint_q, state.joint_qd],
                device=model.device,
            )
        if self._particle_qpos_adr.shape[0] and (write_particles or self._any_pinned):
            wp.launch(
                convert_mj_particles_to_warp_kernel,
                dim=(nworld, self._particle_qpos_adr.shape[0]),
                inputs=[
                    qpos,
                    qvel,
                    self._particle_q0,
                    self._particle_qpos_adr,
                    self._particle_qvel_adr,
                    state_prev.particle_q,
                    state_prev.particle_qd,
                    not write_particles,
                ],
                outputs=[state.particle_q, state.particle_qd],
                device=model.device,
            )

        if update_body_state:
            eval_fk(model, state.joint_q, state.joint_qd, state)

        if is_mjwarp:
            self._update_body_observables(model, state, mj_data, observables)

        # Update actuator forces in joint DOF space.
        qfrc_actuator = (
            observables.qfrc_actuator
            if isinstance(observables, self.Observables) and observables.is_requested(self.ObservableKind.QFRC_ACTUATOR)
            else None
        )
        if qfrc_actuator is not None:
            self._convert_mj_qfrc(model, mj_data, mj_data.qfrc_actuator, nworld, joints_per_world, qfrc_actuator)

        if not isinstance(observables, self.Observables):
            return
        for kind, qfrc in (
            (self.ObservableKind.QFRC_BIAS, observables.qfrc_bias),
            (self.ObservableKind.QFRC_CONSTRAINT, observables.qfrc_constraint),
            (self.ObservableKind.QFRC_FRICTIONLOSS, observables.qfrc_frictionloss),
        ):
            if not observables.is_requested(kind):
                continue
            if kind != self.ObservableKind.QFRC_FRICTIONLOSS:
                mj_qfrc = getattr(mj_data, kind)
            elif is_mjwarp:
                self._mjw_qfrc_frictionloss.zero_()
                wp.launch(
                    frictionloss_force_from_efc_kernel,
                    dim=(nworld, mj_data.njmax),
                    inputs=[
                        mj_data.nefc,
                        mj_data.efc.type,
                        mj_data.efc.id,
                        mj_data.efc.force,
                        int(self._mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF),
                    ],
                    outputs=[self._mjw_qfrc_frictionloss],
                    device=model.device,
                )
                mj_qfrc = self._mjw_qfrc_frictionloss
            else:
                rows = mj_data.efc_type == self._mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF
                mj_qfrc = np.zeros(self.mj_model.nv, dtype=np.float32)
                mj_qfrc[mj_data.efc_id[rows]] = mj_data.efc_force[rows]
            self._convert_mj_qfrc(model, mj_data, mj_qfrc, nworld, joints_per_world, qfrc)

    def _convert_mj_qfrc(
        self,
        model: Model,
        mj_data: Any,
        mj_qfrc: Any,
        nworld: int,
        joints_per_world: int,
        out: wp.array[wp.float32],
    ):
        """Convert a MuJoCo generalized force ``[nworld, nv]``, or ``[nv]`` on the CPU backend, to Newton DOF order."""
        if isinstance(mj_qfrc, wp.array):
            mjw_qfrc = mj_qfrc
            mjw_qpos = mj_data.qpos
        else:
            mjw_qfrc = wp.array([mj_qfrc], dtype=wp.float32, device=model.device)
            mjw_qpos = wp.array([mj_data.qpos], dtype=wp.float32, device=model.device)
        wp.launch(
            convert_qfrc_from_mj_kernel,
            dim=(nworld, joints_per_world),
            inputs=[
                mjw_qfrc,
                mjw_qpos,
                joints_per_world,
                model.joint_type,
                model.joint_q_start,
                model.joint_qd_start,
                model.joint_dof_dim,
                model.joint_child,
                model.joint_X_c,
                model.body_com,
                self.mj_q_start,
                self.mj_qd_start,
            ],
            outputs=[out],
            device=model.device,
        )

    @staticmethod
    def _find_body_collision_filter_pairs(
        model: Model,
        selected_bodies: np.ndarray,
        colliding_shapes: np.ndarray,
        honor_collision_groups: bool = False,
    ):
        """Find body pairs whose colliding shape pairs are all excluded.

        A shape pair is excluded when it is filtered or, with
        ``honor_collision_groups``, when its collision groups reject it. Graph-color
        masks do not encode group exclusions, so the color fallback needs them as
        body excludes; exact and preserved masks already enforce the groups. With
        ``honor_collision_groups``, world-owned shapes take part as body ``-1``,
        which maps to MuJoCo's world body.
        """
        # A body pair is excluded when it has colliding shape pairs and none of
        # them can collide. Owners without colliding shapes need no exclude, so
        # only owners of colliding shapes get a row.
        if not honor_collision_groups and len(model.shape_collision_filter_pairs) == 0:
            return []
        owners = np.append(selected_bodies, -1) if honor_collision_groups else np.asarray(selected_bodies)
        owner_row = np.full(model.body_count + 1, -1, dtype=np.int64)  # index -1 is the world
        owner_row[owners] = np.arange(len(owners))
        shapes = np.asarray(colliding_shapes, dtype=np.int64)
        shape_row = owner_row[model.shape_body.numpy()[shapes]]
        keep = shape_row >= 0
        if honor_collision_groups:
            # Group-0 shapes get zero color masks and never collide; they need no exclude.
            keep &= model.shape_collision_group.numpy()[shapes] != 0
        shapes, shape_row = shapes[keep], shape_row[keep]
        rows, shape_row = np.unique(shape_row, return_inverse=True)
        row_count = len(rows)
        if row_count < 2:
            return []

        # Query small templates directly, as in the exact mask compiler. For
        # larger templates, unpack the replicated store only if it is smaller
        # than the selected shape-pair graph.
        small_template = (
            len(selected_bodies) < model.body_count and len(shapes) <= NEWTON_COLLISION_MASK_MAX_SHAPE_COUNT
        )
        candidate_count = len(shapes) * (len(shapes) - 1) // 2
        if small_template or candidate_count < len(model.shape_collision_filter_pairs):
            first, second = np.triu_indices(len(shapes), k=1)
            cross = shape_row[first] != shape_row[second]
            first, second = first[cross], second[cross]
            filtered = model.shape_collision_filter_mask(np.stack((shapes[first], shapes[second]), axis=1))
            first, second = first[filtered], second[filtered]
        else:
            local_shape = np.full(model.shape_count, -1, dtype=np.int64)
            local_shape[shapes] = np.arange(len(shapes))
            pairs = local_shape[model.shape_collision_filter_pairs_array()]
            pairs = pairs[(pairs[:, 0] >= 0) & (pairs[:, 1] >= 0)]
            pairs = pairs[shape_row[pairs[:, 0]] != shape_row[pairs[:, 1]]]
            first, second = pairs[:, 0], pairs[:, 1]
        row_a, row_b = shape_row[first], shape_row[second]
        low, high = np.minimum(row_a, row_b), np.maximum(row_a, row_b)
        if honor_collision_groups:
            # Group rejections can exclude row pairs without any filter, so count
            # allowed and filtered-but-allowed pairs for every row pair.
            groups = model.shape_collision_group.numpy()[shapes]
            positive, negative = groups > 0, groups < 0
            positive_count = np.bincount(shape_row[positive], minlength=row_count)
            negative_count = np.bincount(shape_row[negative], minlength=row_count)
            # Positive groups meet their own group and every negative group;
            # negative groups meet every nonzero group except their own.
            allowed = (
                np.outer(positive_count, negative_count)
                + np.outer(negative_count, positive_count)
                + np.outer(negative_count, negative_count)
                + SolverMuJoCo._same_group_pair_counts(shape_row[positive], groups[positive], row_count)
                - SolverMuJoCo._same_group_pair_counts(shape_row[negative], groups[negative], row_count)
            )
            weights = SolverMuJoCo._groups_collide(groups[first], groups[second])
            filtered_allowed = np.bincount(low * row_count + high, weights=weights, minlength=row_count * row_count)
            rows_a, rows_b = np.triu_indices(row_count, k=1)
            excluded = allowed[rows_a, rows_b] == filtered_allowed[rows_a * row_count + rows_b]
            rows_a, rows_b = rows_a[excluded], rows_b[excluded]
        else:
            # Only row pairs with filters can be fully filtered: compare their filter
            # counts with their shape-pair counts, without dense row matrices.
            shape_count = np.bincount(shape_row, minlength=row_count)
            keys, filtered_count = np.unique(low * row_count + high, return_counts=True)
            rows_a, rows_b = np.divmod(keys, row_count)
            excluded = filtered_count == shape_count[rows_a] * shape_count[rows_b]
            rows_a, rows_b = rows_a[excluded], rows_b[excluded]
        return [(int(owners[rows[a]]), int(owners[rows[b]])) for a, b in zip(rows_a, rows_b, strict=True)]

    @staticmethod
    def _same_group_pair_counts(shape_row: np.ndarray, groups: np.ndarray, row_count: int) -> np.ndarray:
        """Count shape pairs that share a collision group, per pair of rows."""
        counts = np.zeros((row_count, row_count), dtype=np.int64)
        if len(groups) == 0:
            return counts
        (group, row), size = np.unique(np.stack((groups, shape_row)), axis=1, return_counts=True)
        starts = np.flatnonzero(np.diff(group, prepend=group[0] - 1))
        for begin, end in zip(starts, [*starts[1:], len(group)], strict=True):
            members = row[begin:end]
            counts[np.ix_(members, members)] += np.outer(size[begin:end], size[begin:end])
        return counts

    @staticmethod
    def _compile_newton_collision_masks(model: Model, selected_shapes: np.ndarray):
        """Compile selected Newton groups and filters into MuJoCo masks."""
        groups = model.shape_collision_group.numpy()[selected_shapes]
        # The exact compiler materializes a dense pair graph. Enforce its size
        # limit before even reading sparse filters; the fallback needs only the
        # selected collision groups.
        if selected_shapes.shape[0] > NEWTON_COLLISION_MASK_MAX_SHAPE_COUNT:
            return compile_newton_collision_graph(groups)

        # Query only the bounded selected-shape graph. Materializing the global
        # sparse pair array scales this template conversion with replicated worlds.
        shape_a, shape_b = np.triu_indices(selected_shapes.shape[0], k=1)
        candidate_pairs = np.column_stack((selected_shapes[shape_a], selected_shapes[shape_b]))
        filtered = model.shape_collision_filter_mask(candidate_pairs)
        local_filter_pairs = np.column_stack((shape_a[filtered], shape_b[filtered]))
        return compile_newton_collision_graph(groups, excluded_pairs=local_filter_pairs)

    @staticmethod
    def _compile_group_collision_masks(
        model: Model,
        selected_shapes: np.ndarray,
        body_filters: Iterable[tuple[int, int]],
    ):
        """Compile collision groups alone, or return ``None`` unless body excludes cover every pair filter."""
        masks = compile_newton_collision_groups(model.shape_collision_group.numpy()[selected_shapes])
        if masks is None:
            return None
        collision_type = np.zeros(model.shape_count, dtype=np.uint32)
        collision_affinity = np.zeros(model.shape_count, dtype=np.uint32)
        collision_type[selected_shapes] = masks.collision_type
        collision_affinity[selected_shapes] = masks.collision_affinity
        if not SolverMuJoCo._masks_cover_collision_filters(
            model, selected_shapes, collision_type, collision_affinity, body_filters
        ):
            return None
        return masks

    @staticmethod
    def _masks_cover_collision_filters(
        model: Model,
        selected_shapes: np.ndarray,
        collision_type: np.ndarray,
        collision_affinity: np.ndarray,
        body_filters: Iterable[tuple[int, int]],
    ) -> bool:
        """Return whether masks and body excludes cover Newton pair filters."""
        shape_count = selected_shapes.shape[0]
        # The sparse filter set spans every replicated world; read it only when
        # it is smaller than the candidate pairs of the selected shapes.
        if shape_count * (shape_count - 1) // 2 < len(model.shape_collision_filter_pairs):
            shape_a, shape_b = np.triu_indices(shape_count, k=1)
            filter_pairs = np.column_stack((selected_shapes[shape_a], selected_shapes[shape_b]))
            filter_pairs = filter_pairs[model.shape_collision_filter_mask(filter_pairs)]
        else:
            filter_pairs = model.shape_collision_filter_pairs_array()
            selected = np.zeros(model.shape_count, dtype=bool)
            selected[selected_shapes] = True
            filter_pairs = filter_pairs[selected[filter_pairs[:, 0]] & selected[filter_pairs[:, 1]]]
        if filter_pairs.shape[0] == 0:
            return True

        collision_type = (collision_type.astype(np.int64, copy=False) & np.int64(0xFFFFFFFF)).astype(np.uint32)
        collision_affinity = (collision_affinity.astype(np.int64, copy=False) & np.int64(0xFFFFFFFF)).astype(np.uint32)
        shape_a = filter_pairs[:, 0]
        shape_b = filter_pairs[:, 1]
        raw_masks_allow = ((collision_type[shape_a] & collision_affinity[shape_b]) != 0) | (
            (collision_type[shape_b] & collision_affinity[shape_a]) != 0
        )
        remaining_pairs = filter_pairs[raw_masks_allow]
        if remaining_pairs.shape[0] == 0:
            return True

        body_filter_set = {tuple(sorted((int(body_a), int(body_b)))) for body_a, body_b in body_filters}
        shape_body = model.shape_body.numpy()
        for shape_a, shape_b in remaining_pairs:
            body_a = int(shape_body[shape_a])
            body_b = int(shape_body[shape_b])
            # MuJoCo never generates automatic contacts between geoms on the
            # same body; whole-body Newton filters are emitted as excludes.
            if body_a == body_b or tuple(sorted((body_a, body_b))) in body_filter_set:
                continue
            return False
        return True

    @staticmethod
    def _color_collision_shapes(
        model: Model, selected_shapes: np.ndarray, visualize_graph: bool = False, shape_labels: list[str] | None = None
    ) -> np.ndarray:
        """
        Find a graph coloring of the collision filter pairs in the model.
        Shapes within the same color cannot collide with each other.
        Shapes can only collide with shapes of different colors.

        Args:
            model: The model to color the collision shapes of.
            selected_shapes: The indices of the collision shapes to color.
            visualize_graph: Whether to visualize the graph coloring.
            shape_labels: The labels of the shapes, only used for visualization.

        Returns:
            np.ndarray: An integer array of shape (num_shapes,), where each element is the color of the corresponding shape.
        """
        # we first create a mapping from selected shape to local color shape index
        # to reduce the number of nodes in the graph to only the number of selected shapes
        # without any gaps between the indices (otherwise we have to allocate max(selected_shapes) + 1 nodes)
        to_color_shape_index = {}
        for i, shape in enumerate(selected_shapes):
            to_color_shape_index[shape] = i
        # find graph coloring of collision filter pairs
        num_shapes = len(selected_shapes)
        shape_a, shape_b = np.triu_indices(num_shapes, k=1)
        shape_collision_group_np = model.shape_collision_group.numpy()
        cgroup = shape_collision_group_np[selected_shapes]
        # edges representing colliding shape pairs
        candidate_pairs = np.stack((selected_shapes[shape_a], selected_shapes[shape_b]), axis=1)
        filtered = model.shape_collision_filter_mask(candidate_pairs)
        edge_mask = ~filtered & SolverMuJoCo._groups_collide(cgroup[shape_a], cgroup[shape_b])
        graph_edges = np.stack((shape_a[edge_mask], shape_b[edge_mask]), axis=1).astype(np.int32)
        shape_color = np.zeros(model.shape_count, dtype=np.int32)
        if len(graph_edges) > 0:
            color_groups = color_graph(
                num_nodes=num_shapes,
                graph_edge_indices=wp.array(graph_edges, dtype=wp.int32),
                balance_colors=False,
            )
            for color, group in enumerate(color_groups):
                shape_color[selected_shapes[group]] = color
            if visualize_graph:
                plot_graph(
                    vertices=np.arange(num_shapes),
                    edges=graph_edges,
                    node_labels=[shape_labels[i] for i in selected_shapes] if shape_labels is not None else None,
                    node_colors=[shape_color[i] for i in selected_shapes],
                )

        return shape_color

    @staticmethod
    def _groups_collide(group_a: np.ndarray, group_b: np.ndarray) -> np.ndarray:
        """Apply Newton's collision-group rule elementwise.

        Group 0 collides with nothing, a positive group collides with itself and
        with negative groups, and a negative group collides with every group
        except itself.
        """
        allowed = (group_a != 0) & (group_b != 0)
        return allowed & (
            ((group_a > 0) & ((group_a == group_b) | (group_b < 0))) | ((group_a < 0) & (group_a != group_b))
        )

    @staticmethod
    def _collision_color_masks(color: int) -> tuple[int, int]:
        """Encode a collision color as signed MuJoCo ``contype`` and ``conaffinity`` masks."""
        if color >= 32:
            return 1, 1

        uint32_mask = (1 << 32) - 1
        contype = 1 << color
        conaffinity = uint32_mask & ~contype

        def as_signed_int32(mask: int) -> int:
            return mask if mask < (1 << 31) else mask - (1 << 32)

        return as_signed_int32(contype), as_signed_int32(conaffinity)

    def get_max_contact_count(self) -> int:
        """Return the configured rigid contact export capacity.

        With ``use_mujoco_cpu=True``, this is the resolved ``nconmax``.
        Excess runtime contacts are omitted from export with a warning.
        """
        if self.use_mujoco_cpu:
            return self.mjw_data.naconmax // self.mjw_data.nworld
        return self.mjw_data.naconmax

    @override
    def update_contacts(self, contacts: Contacts, state: State | None = None) -> None:
        """Update contact geometry from MuJoCo.

        Writes the contacts detected by MuJoCo into the rigid-contact geometry arrays of
        ``contacts``. Request :attr:`~newton.solvers.SolverBase.ObservableKind.CONTACT_F`
        and pass the resulting container to :meth:`step` to obtain contact forces.
        """
        self._populate_contact_observables(contacts, None)

    def _populate_contact_observables(
        self,
        contacts: Contacts,
        contact_f: wp.array[wp.spatial_vector] | None,
        *,
        preserve_geometry: bool = False,
        warning_stacklevel: int = 4,
    ) -> None:
        """Export MuJoCo geometry, or map forces to unchanged Newton collision rows."""
        self._apply_module_options()
        if self.use_mujoco_cpu:
            self._populate_mjc_contact_observables(contacts, contact_f, warning_stacklevel=warning_stacklevel)
        else:
            # TODO: ensure that class invariants are preserved
            # TODO: fill actual contact arrays instead of creating new ones
            mj_data = self.mjw_data
            mj_contact = mj_data.contact

            if not preserve_geometry and mj_data.naconmax > contacts.rigid_contact_max:
                raise ValueError(
                    f"MuJoCo naconmax ({mj_data.naconmax}) exceeds contacts.rigid_contact_max "
                    f"({contacts.rigid_contact_max}). Create Contacts with at least "
                    f"rigid_contact_max={mj_data.naconmax}."
                )

            if contact_f is not None:
                contact_f.zero_()
            wp.launch(
                self._convert_mjw_contacts_to_newton_kernel,
                dim=contacts.rigid_contact_max if preserve_geometry else mj_data.naconmax,
                inputs=[
                    self.mjc_geom_to_newton_shape,
                    self.mjw_model.opt.cone,
                    mj_data.nacon,
                    mj_contact.pos,
                    mj_contact.frame,
                    mj_contact.friction,
                    mj_contact.dist,
                    mj_contact.dim,
                    mj_contact.geom,
                    mj_contact.efc_address,
                    mj_contact.worldid,
                    mj_contact.adhesion,
                    mj_data.efc.force,
                    self.mjw_model.geom_bodyid,
                    mj_data.xpos,
                    mj_data.xquat,
                    self._contact_tid_to_cid if preserve_geometry else None,
                    mj_data.xipos,
                ],
                outputs=[
                    contacts.rigid_contact_count,
                    contacts.rigid_contact_shape0,
                    contacts.rigid_contact_shape1,
                    contacts.rigid_contact_point0,
                    contacts.rigid_contact_point1,
                    contacts.rigid_contact_normal,
                    contact_f,
                ],
                device=self.model.device,
            )
            if not preserve_geometry:
                contacts.n_contacts = mj_data.nacon

    def _populate_mjc_contact_observables(
        self, contacts: Contacts, contact_f: wp.array[wp.spatial_vector] | None, *, warning_stacklevel: int
    ) -> None:
        """Export MuJoCo CPU contact geometry and world-frame wrenches."""
        data = self.mj_data
        capacity = min(self.get_max_contact_count(), contacts.rigid_contact_max)
        count = min(data.ncon, capacity)
        if count < data.ncon:
            warnings.warn(
                f"MuJoCo contact count ({data.ncon}) exceeds contact export capacity "
                f"({capacity}); exporting only the first {count} contacts. "
                "Increase nconmax and rigid_contact_max to export all contacts.",
                NewtonWarning,
                stacklevel=warning_stacklevel,
            )

        if count:
            # MuJoCo points already lie on the surfaces, unlike offset pipeline points.
            contacts.rigid_contact_offset0[:count].zero_()
            contacts.rigid_contact_offset1[:count].zero_()
            mj_contact = data.contact
            geoms = mj_contact.geom[:count]
            # MuJoCo CPU simulates only the template world when worlds are separate.
            # A flex side of the contact has geom -1; it has no Newton shape and stays in world frame.
            rigid = geoms >= 0
            shapes = np.full_like(geoms, -1)
            shapes[rigid] = self.mjc_geom_to_newton_shape.numpy()[0][geoms[rigid]]
            frames = mj_contact.frame[:count].reshape(count, 3, 3)
            normals = frames[:, 0]
            bodies = np.zeros_like(geoms)
            bodies[rigid] = self.mj_model.geom_bodyid[geoms[rigid]]
            points_world = mj_contact.pos[:count, None, :] + (
                mj_contact.dist[:count, None, None] * normals[:, None, :] * np.array([-0.5, 0.5])[None, :, None]
            )
            points_local = np.einsum(
                "nbi,nbij->nbj", points_world - data.xpos[bodies], data.xmat[bodies].reshape(count, 2, 3, 3)
            )
            for target, values in (
                (contacts.rigid_contact_shape0, shapes[:, 0]),
                (contacts.rigid_contact_shape1, shapes[:, 1]),
                (contacts.rigid_contact_point0, points_local[:, 0]),
                (contacts.rigid_contact_point1, points_local[:, 1]),
                (contacts.rigid_contact_normal, normals),
            ):
                wp.copy(target, wp.array(values, dtype=target.dtype, device=target.device), count=count)

            if contact_f is not None:
                forces = np.empty((count, 6), dtype=np.float64)
                for index in range(count):
                    self._mujoco.mj_contactForce(self.mj_model, data, index, forces[index])
                # Rotate force and torque from the contact frame to the world frame,
                # then negate the wrench on MuJoCo's second geom to get it on shape0.
                forces_world = -np.einsum("nbi,nij->nbj", forces.reshape(count, 2, 3), frames).reshape(count, 6)
                reference = np.where((bodies[:, 0] > 0)[:, None], data.xipos[bodies[:, 0]], 0.0)
                forces_world[:, 3:] += np.cross(mj_contact.pos[:count] - reference, forces_world[:, :3])
                wp.copy(
                    contact_f, wp.array(forces_world, dtype=wp.spatial_vector, device=contact_f.device), count=count
                )

        contacts.rigid_contact_count.fill_(count)
        contacts.n_contacts = contacts.rigid_contact_count

    def _convert_to_mjc(
        self,
        model: Model,
        state: State | None = None,
        *,
        separate_worlds: bool | None = None,
        iterations: int | None = None,
        ls_iterations: int | None = None,
        ccd_iterations: int | None = None,
        sdf_iterations: int | None = None,
        noslip_iterations: int | None = None,
        noslip_tolerance: float | None = None,
        njmax: int | None = None,  # number of constraints per world
        njmax_nnz: int | None = None,
        nconmax: int | None = None,
        solver: int | str | None = None,
        integrator: int | str | None = None,
        enableflags: int = 0,
        disableflags: int = 0,
        disable_contacts: bool = False,
        impratio: float | None = None,
        tolerance: float | None = None,
        ls_tolerance: float | None = None,
        ccd_tolerance: float | None = None,
        sleep_tolerance: float | None = None,
        density: float | None = None,
        viscosity: float | None = None,
        wind: tuple | None = None,
        magnetic: tuple | None = None,
        cone: int | str | None = None,
        jacobian: int | str | None = None,
        target_filename: str | None = None,
        skip_visual_only_geoms: bool = True,
        include_sites: bool = True,
    ) -> tuple[MjWarpModel, MjWarpData, MjModel, MjData]:
        """
        Convert a Newton model and state to MuJoCo (Warp) model and data.

        See ``docs/solvers/mujoco.rst`` for user-facing documentation of
        all conversions performed here.  Keep that file in sync when changing
        this method.

        Solver options (e.g., ``impratio``) follow this resolution priority:

        1. **Constructor argument** - If provided, same value is used for all worlds.
        2. **Newton model custom attribute** (``model.mujoco.<option>``) - Supports per-world values.
        3. **MuJoCo default** - Used if neither of the above is set.

        Args:
            model: The Newton model to convert.
            state: The Newton state to convert (optional).
            separate_worlds: If True, each world is a separate MuJoCo simulation. If None, defaults to True.
            iterations: Maximum solver iterations. If None, uses model custom attribute or MuJoCo's default (100).
            ls_iterations: Maximum line search iterations. If None, uses model custom attribute or MuJoCo's default (50).
            njmax: Maximum number of constraints per world.
            njmax_nnz: Sparse constraint Jacobian nonzero capacity per world.
            nconmax: Maximum number of contacts.
            solver: Constraint solver type ("cg" or "newton"). If None, uses model custom attribute or Newton's default ("newton").
            integrator: Integration method ("euler", "rk4", "implicit", "implicitfast", "discrete"). If None, uses model custom attribute or Newton's default ("implicitfast").
            enableflags: MuJoCo enable flags bitmask.
            disableflags: MuJoCo disable flags bitmask.
            disable_contacts: If True, disable contact computation.
            impratio: Impedance ratio for contacts. If None, uses model custom attribute or MuJoCo default (1.0).
            tolerance: Solver tolerance. If None, uses model custom attribute or MuJoCo default (1e-8).
            ls_tolerance: Line search tolerance. If None, uses model custom attribute or MuJoCo default (0.01).
            ccd_tolerance: CCD tolerance. If None, uses model custom attribute or MuJoCo default (1e-6).
            sleep_tolerance: Sleep velocity tolerance. If None, uses model custom attribute or MuJoCo default (0.001).
            density: Medium density. If None, uses model custom attribute or MuJoCo default (0.0).
            viscosity: Medium viscosity. If None, uses model custom attribute or MuJoCo default (0.0).
            wind: Wind velocity vector (x, y, z). If None, uses model custom attribute or MuJoCo default (0, 0, 0).
            magnetic: Magnetic flux vector (x, y, z). If None, uses model custom attribute or MuJoCo default (0, -0.5, 0).
            cone: Friction cone type ("pyramidal" or "elliptic"). If None, uses model custom attribute or Newton's default ("pyramidal").
            jacobian: Jacobian computation method ("dense", "sparse", or "auto"). If None, uses model custom attribute or MuJoCo default ("auto").
            target_filename: Optional path to save generated MJCF file.
            skip_visual_only_geoms: If True, skip geoms that are visual-only.
            include_sites: If True, include sites in the model.

        Returns:
            tuple[MjWarpModel, MjWarpData, MjModel, MjData]: Model and data objects for
                ``mujoco_warp`` and MuJoCo.
        """
        particle_world = model.particle_world.numpy() if self._flex_particles.any() else np.empty(0, dtype=np.int32)
        if not model.joint_count and not len(particle_world):
            raise ValueError("The model must have at least one joint or particle to be able to convert it to MuJoCo.")

        # Set default for separate_worlds if None
        if separate_worlds is None:
            separate_worlds = True

        # Validate that separate_worlds=False is only used with single world
        if not separate_worlds and model.world_count > 1:
            raise ValueError(
                f"separate_worlds=False is only supported for single-world models; got world_count={model.world_count}."
            )

        # Separate MuJoCo worlds map to Newton worlds by index. A single MuJoCo world simulates world 0 and
        # global world -1, and uses world 0's options when that world owns entities.
        self._option_world = 0
        if not separate_worlds:
            flex_particles = np.flatnonzero(self._flex_particles)
            entity_world = np.concatenate((model.body_world.numpy(), particle_world[flex_particles]))
            # Kinematic bodies and massless or inactive flex particles become static MuJoCo bodies.
            entity_dynamic = np.concatenate(
                (
                    (model.body_flags.numpy() & int(BodyFlags.KINEMATIC)) == 0,
                    (model.particle_mass.numpy()[flex_particles] > 0.0)
                    & (model.particle_flags.numpy()[flex_particles] & int(ParticleFlags.ACTIVE) != 0),
                )
            )
            self._option_world = 0 if np.any(entity_world == 0) else -1
            gravity = model.gravity.numpy()
            # A MuJoCo world has one gravity, so dynamic global entities must have world 0's.
            if (
                self._option_world == 0
                and np.any(entity_world[entity_dynamic] == -1)
                and not np.array_equal(gravity[0], gravity[-1])
            ):
                raise ValueError(
                    "SolverMuJoCo simulates the bodies and flex particles of global world -1 and world 0 in one "
                    f"MuJoCo world, which has one gravity, but got {gravity[-1]} for global world -1 and "
                    f"{gravity[0]} for world 0. Set both to the same value, or move the dynamic global bodies and "
                    "flex particles into world 0."
                )

        # Validate model compatibility with separate_worlds mode
        if separate_worlds:
            self._validate_model_for_separate_worlds(model, particle_world)
            if self.enable_sleeping and model.world_count > 1:
                dofs_per_world = model.joint_dof_count // model.world_count
                joint_qd = model.joint_qd.numpy().reshape(model.world_count, dofs_per_world)
                differing_worlds = np.flatnonzero(np.any(joint_qd != joint_qd[0], axis=1))
                if differing_worlds.size:
                    world = int(differing_worlds[0])
                    raise ValueError(
                        "enable_sleeping=True requires identical default joint velocities in every world "
                        f"because MuJoCo Warp uses one shared initial sleep state; world {world} differs from world 0."
                    )

        mujoco, mujoco_warp = self.import_mujoco()

        actuator_args = {
            # "ctrllimited": True,
            # "ctrlrange": (-1.0, 1.0),
            "gear": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "trntype": mujoco.mjtTrn.mjTRN_JOINT,
            # motor actuation properties (already the default settings in Mujoco)
            "gainprm": [1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            "biasprm": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "dyntype": mujoco.mjtDyn.mjDYN_NONE,
            "gaintype": mujoco.mjtGain.mjGAIN_FIXED,
            "biastype": mujoco.mjtBias.mjBIAS_AFFINE,
        }

        # Convert string enum values to integers using the static parser methods
        # (these methods handle both string and int inputs)
        # Only convert if not None - will check custom attributes later if None
        if solver is not None:
            solver = self._parse_solver(solver)
        if integrator is not None:
            integrator = self._parse_integrator(integrator)
        if cone is not None:
            cone = self._parse_cone(cone)
        if jacobian is not None:
            jacobian = self._parse_jacobian(jacobian)

        def quat_to_mjc(q):
            # convert from xyzw to wxyz
            # For Warp kernel equivalent, see quat_xyzw_to_wxyz() in kernels.py
            return [q[3], q[0], q[1], q[2]]

        # Solver option resolution priority (highest to lowest):
        #   1. Constructor argument (e.g., impratio=5.0) - same value for all worlds
        #   2. Newton model custom attribute (model.mujoco.<option>) - supports per-world values
        #   3. MuJoCo default

        # Track which WORLD frequency options were overridden by constructor
        overridden_options = set()

        # Get mujoco custom attributes once
        mujoco_attrs = getattr(model, "mujoco", None)
        if sleep_tolerance is None and mujoco_attrs and hasattr(mujoco_attrs, "sleep_tolerance"):
            # Validate only the world entries MuJoCo reads.
            option_worlds = self._option_worlds(model, separate_worlds)
            sleep_tolerance_values = mujoco_attrs.sleep_tolerance.numpy()[option_worlds]
            invalid_sleep_tolerance = ~np.isfinite(sleep_tolerance_values) | (sleep_tolerance_values < 0.0)
            if np.any(invalid_sleep_tolerance):
                first_invalid = int(np.flatnonzero(invalid_sleep_tolerance)[0])
                value = sleep_tolerance_values[first_invalid]
                raise ValueError(
                    "model.mujoco.sleep_tolerance values must be finite and non-negative; "
                    f"got {value} at world {int(option_worlds[first_invalid])}."
                )

        # Helper to resolve scalar option value
        def resolve_option(name: str, constructor_value):
            """Resolve scalar option from constructor > model attribute > None (use MuJoCo default)."""
            if constructor_value is not None:
                overridden_options.add(name)
                return constructor_value
            if mujoco_attrs and hasattr(mujoco_attrs, name):
                # Initialize from the option world: the template world, or the global world.
                return float(getattr(mujoco_attrs, name).numpy()[self._option_world])
            return None

        # Helper to resolve vector option value
        def resolve_vector_option(name: str, constructor_value):
            """Resolve vector option from constructor > model attribute > None (use MuJoCo default)."""
            if constructor_value is not None:
                overridden_options.add(name)
                return constructor_value
            if mujoco_attrs and hasattr(mujoco_attrs, name):
                # Initialize from the option world: the template world, or the global world.
                vec = getattr(mujoco_attrs, name).numpy()[self._option_world]
                return tuple(vec)
            return None

        # Resolve all WORLD frequency scalar options
        impratio = resolve_option("impratio", impratio)
        tolerance = resolve_option("tolerance", tolerance)
        ls_tolerance = resolve_option("ls_tolerance", ls_tolerance)
        ccd_tolerance = resolve_option("ccd_tolerance", ccd_tolerance)
        sleep_tolerance = resolve_option("sleep_tolerance", sleep_tolerance)
        density = resolve_option("density", density)
        viscosity = resolve_option("viscosity", viscosity)
        if sleep_tolerance is not None and (not math.isfinite(sleep_tolerance) or sleep_tolerance < 0.0):
            raise ValueError(f"sleep_tolerance must be finite and non-negative, got {sleep_tolerance}.")

        # Resolve WORLD frequency vector options
        wind = resolve_vector_option("wind", wind)
        magnetic = resolve_vector_option("magnetic", magnetic)

        # Resolve ONCE frequency numeric options from custom attributes if not provided
        if iterations is None and mujoco_attrs and hasattr(mujoco_attrs, "iterations"):
            iterations = int(mujoco_attrs.iterations.numpy()[0])
        if ls_iterations is None and mujoco_attrs and hasattr(mujoco_attrs, "ls_iterations"):
            ls_iterations = int(mujoco_attrs.ls_iterations.numpy()[0])
        if ccd_iterations is None and mujoco_attrs and hasattr(mujoco_attrs, "ccd_iterations"):
            ccd_iterations = int(mujoco_attrs.ccd_iterations.numpy()[0])
        if sdf_iterations is None and mujoco_attrs and hasattr(mujoco_attrs, "sdf_iterations"):
            sdf_iterations = int(mujoco_attrs.sdf_iterations.numpy()[0])
        if mujoco_attrs and hasattr(mujoco_attrs, "sdf_initpoints") and mujoco_attrs.sdf_initpoints.numpy()[0] != 40:
            warnings.warn(_SDF_INITPOINTS_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=3)
        if noslip_iterations is None and mujoco_attrs and hasattr(mujoco_attrs, "noslip_iterations"):
            noslip_iterations = int(mujoco_attrs.noslip_iterations.numpy()[0])
        if noslip_tolerance is None and mujoco_attrs and hasattr(mujoco_attrs, "noslip_tolerance"):
            noslip_tolerance = float(mujoco_attrs.noslip_tolerance.numpy()[0])

        # Set defaults for numeric options if still None (use MuJoCo defaults)
        if iterations is None:
            iterations = 100
        if ls_iterations is None:
            ls_iterations = 50

        # Resolve ONCE frequency enum options from custom attributes if not provided
        if solver is None and mujoco_attrs and hasattr(mujoco_attrs, "solver"):
            solver = int(mujoco_attrs.solver.numpy()[0])
        integrator_given = integrator is not None
        if integrator is None and mujoco_attrs and hasattr(mujoco_attrs, "integrator"):
            integrator = int(mujoco_attrs.integrator.numpy()[0])
        if cone is None and mujoco_attrs and hasattr(mujoco_attrs, "cone"):
            cone = int(mujoco_attrs.cone.numpy()[0])
        if jacobian is None and mujoco_attrs and hasattr(mujoco_attrs, "jacobian"):
            jacobian = int(mujoco_attrs.jacobian.numpy()[0])

        # Set defaults for enum options if still None (use Newton defaults, not MuJoCo defaults)
        if solver is None:
            solver = mujoco.mjtSolver.mjSOL_NEWTON  # Newton default (not CG)
        if integrator is None:
            integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST  # Newton default (not Euler)
        implicit = (mujoco.mjtIntegrator.mjINT_IMPLICIT, mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
        if len(particle_world) and not integrator_given and integrator in implicit:
            # MuJoCo integrates flex elasticity only with the discrete integrator.
            integrator = mujoco.mjtIntegrator.mjINT_DISCRETE
        if cone is None:
            cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
        if jacobian is None:
            jacobian = mujoco.mjtJacobian.mjJAC_AUTO
        if enableflags & mujoco.mjtEnableBit.mjENBL_SLEEP and solver != mujoco.mjtSolver.mjSOL_NEWTON:
            raise ValueError("enable_sleeping=True requires solver='newton'.")
        if enableflags & mujoco.mjtEnableBit.mjENBL_SLEEP and integrator == mujoco.mjtIntegrator.mjINT_RK4:
            raise ValueError("enable_sleeping=True does not support integrator='rk4'.")

        spec = mujoco.MjSpec()
        spec.option.enableflags = enableflags
        spec.option.disableflags = disableflags
        spec.option.gravity = np.array([*model.gravity.numpy()[self._option_world]])
        spec.option.solver = solver
        spec.option.integrator = integrator
        spec.option.iterations = iterations
        spec.option.ls_iterations = ls_iterations
        spec.option.cone = cone
        spec.option.jacobian = jacobian

        # Set ONCE frequency numeric options (use MuJoCo defaults if None)
        if ccd_iterations is not None:
            spec.option.ccd_iterations = ccd_iterations
        if sdf_iterations is not None:
            spec.option.sdf_iterations = sdf_iterations
        if noslip_iterations is not None:
            spec.option.noslip_iterations = noslip_iterations
        if noslip_tolerance is not None:
            spec.option.noslip_tolerance = noslip_tolerance

        # Set WORLD frequency options (use MuJoCo defaults if None)
        if impratio is not None:
            spec.option.impratio = impratio
        if tolerance is not None:
            spec.option.tolerance = tolerance
        if ls_tolerance is not None:
            spec.option.ls_tolerance = ls_tolerance
        if ccd_tolerance is not None:
            spec.option.ccd_tolerance = ccd_tolerance
        if sleep_tolerance is not None:
            spec.option.sleep_tolerance = sleep_tolerance
        if density is not None:
            spec.option.density = density
        if viscosity is not None:
            spec.option.viscosity = viscosity
        if wind is not None:
            spec.option.wind = np.array(wind)
        if magnetic is not None:
            spec.option.magnetic = np.array(magnetic)

        if mujoco_attrs and hasattr(mujoco_attrs, "autolimits"):
            spec.compiler.autolimits = bool(mujoco_attrs.autolimits.numpy()[0])

        joint_parent = model.joint_parent.numpy()
        joint_child = model.joint_child.numpy()
        joint_articulation = model.joint_articulation.numpy()
        joint_parent_xform = model.joint_X_p.numpy()
        joint_child_xform = model.joint_X_c.numpy()
        joint_limit_lower = model.joint_limit_lower.numpy()
        joint_limit_upper = model.joint_limit_upper.numpy()
        joint_type = model.joint_type.numpy()
        joint_axis = model.joint_axis.numpy()
        joint_dof_dim = model.joint_dof_dim.numpy().reshape(-1, 2)
        joint_qd_start = model.joint_qd_start.numpy()
        joint_target_q_start = model.joint_target_q_start.numpy()
        joint_q_start = model.joint_q_start.numpy()
        joint_armature = model.joint_armature.numpy()
        joint_effort_limit = model.joint_effort_limit.numpy()
        # Per-DOF actuator arrays
        joint_target_mode = model.joint_target_mode.numpy()
        joint_target_ke = model.joint_target_ke.numpy()
        joint_target_kd = model.joint_target_kd.numpy()
        # MoJoCo doesn't have velocity limit
        # joint_velocity_limit = model.joint_velocity_limit.numpy()
        joint_friction = model.joint_friction.numpy()
        joint_world = model.joint_world.numpy()
        body_flags = model.body_flags.numpy()
        body_q = model.body_q.numpy()
        body_mass = model.body_mass.numpy()
        body_inertia = model.body_inertia.numpy()
        body_com = model.body_com.numpy()
        body_world = model.body_world.numpy()
        shape_transform = model.shape_transform.numpy()
        shape_type = model.shape_type.numpy()
        # MuJoCo requires every size component to be positive, so conversion below
        # fills unused zero components. Keep those edits isolated from the model's
        # CPU-backed Warp array, for which ``numpy()`` may return a writable view.
        shape_size = model.shape_scale.numpy().copy()
        # A variant row is a geom or site by its role, even when it is empty at construction.
        shape_flags = model._shape_option_flags() if model._has_variant_rows else model.shape_flags.numpy()
        shape_collision_group = model.shape_collision_group.numpy()
        shape_world = model.shape_world.numpy()
        shape_mu = model.shape_material_mu.numpy()
        shape_ke = model.shape_material_ke.numpy()
        shape_kd = model.shape_material_kd.numpy()
        shape_mu_torsional = model.shape_material_mu_torsional.numpy()
        shape_mu_rolling = model.shape_material_mu_rolling.numpy()
        shape_margin = model.shape_margin.numpy()
        shape_gap = model.shape_gap.numpy()

        # retrieve MuJoCo-specific attributes
        mujoco_attrs = getattr(model, "mujoco", None)

        def get_custom_attribute(name: str) -> np.ndarray | None:
            if mujoco_attrs is None:
                return None
            attr = getattr(mujoco_attrs, name, None)
            if attr is None:
                return None
            return attr.numpy()

        shape_mjc_contype = get_custom_attribute("contype")
        shape_mjc_conaffinity = get_custom_attribute("conaffinity")
        shape_mjc_collision_mask_domain = get_custom_attribute("collision_mask_domain")
        shape_condim = resolve_shape_condim(model)
        shape_rolling_without_torsion = shapes_rolling_without_torsion(model)
        shape_geom_group = get_custom_attribute("geom_group")
        shape_hfield_base = get_custom_attribute("hfield_base")
        shape_priority = get_custom_attribute("geom_priority")
        shape_geom_solimp = get_custom_attribute("geom_solimp")
        shape_geom_solmix = get_custom_attribute("geom_solmix")
        if shape_geom_solmix is not None and np.any(shape_geom_solmix != 1.0):
            warnings.warn(_GEOM_SOLMIX_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=3)
        shape_mjc_solref = get_custom_attribute("solref")
        shape_mjc_solref_mode = get_custom_attribute("solref_mode")
        joint_dof_limit_margin = get_custom_attribute("limit_margin")
        joint_solimp_limit = get_custom_attribute("solimplimit")
        joint_solref_limit = get_custom_attribute("solreflimit")
        joint_solref_limit_mode = get_custom_attribute("solreflimit_mode")
        joint_dof_solref = get_custom_attribute("solreffriction")
        joint_dof_solimp = get_custom_attribute("solimpfriction")
        joint_stiffness = model.joint_stiffness.numpy()
        joint_damping = model.joint_damping.numpy() if model.joint_damping is not None else None
        joint_actgravcomp = get_custom_attribute("jnt_actgravcomp")
        body_gravcomp = get_custom_attribute("gravcomp")
        body_sleep_policy = get_custom_attribute("sleep_policy")
        joint_rest_q = model.joint_rest_q.numpy()
        joint_ref = get_custom_attribute("dof_ref")

        def joint_has_raw_limit_solref(dof_idx: int) -> bool:
            if joint_solref_limit is None:
                return False
            if joint_solref_limit_mode is not None:
                return int(joint_solref_limit_mode[dof_idx]) == SOLREF_MODE_RAW
            return bool(np.any(joint_solref_limit[dof_idx] != 0.0))

        # Read the per-row equality arrays through the None-safe helper. finalize() materializes
        # these as shape-stable empty arrays even with no constraints, but the None-safe path keeps
        # this robust for models assembled without the standard custom-attribute pipeline.
        eq_constraint_type = get_custom_attribute("equality_constraint_type")
        eq_constraint_body1 = get_custom_attribute("equality_constraint_body1")
        eq_constraint_body2 = get_custom_attribute("equality_constraint_body2")
        eq_constraint_anchor = get_custom_attribute("equality_constraint_anchor")
        eq_constraint_torquescale = get_custom_attribute("equality_constraint_torquescale")
        eq_constraint_relpose = get_custom_attribute("equality_constraint_relpose")
        eq_constraint_joint1 = get_custom_attribute("equality_constraint_joint1")
        eq_constraint_joint2 = get_custom_attribute("equality_constraint_joint2")
        eq_constraint_joint1_dof = get_custom_attribute("equality_constraint_joint1_dof")
        eq_constraint_joint2_dof = get_custom_attribute("equality_constraint_joint2_dof")
        eq_constraint_tendon1 = get_custom_attribute("equality_constraint_tendon1")
        eq_constraint_tendon2 = get_custom_attribute("equality_constraint_tendon2")
        eq_constraint_polycoef = get_custom_attribute("equality_constraint_polycoef")
        eq_constraint_enabled = get_custom_attribute("equality_constraint_enabled")
        eq_constraint_world = get_custom_attribute("equality_constraint_world")
        eq_constraint_solref = get_custom_attribute("eq_solref")
        eq_constraint_solimp = get_custom_attribute("eq_solimp")
        eq_constraint_target_kind = get_custom_attribute("equality_constraint_target_kind")
        eq_constraint_target = get_custom_attribute("equality_constraint_target")
        eq_constraint_objtype = get_custom_attribute("equality_constraint_objtype")

        joint_mimic_joint = model.joint_mimic_joint.numpy()
        joint_mimic_coeffs = model.joint_mimic_coeffs.numpy()

        # mapping from joint axis to actuator index
        # axis_to_actuator[i, 0] = position actuator index
        # axis_to_actuator[i, 1] = velocity actuator index
        axis_to_actuator = np.zeros((model.joint_dof_count, 2), dtype=np.int32) - 1
        actuator_count = 0

        # Track actuator mapping as they're created (indexed by MuJoCo actuator order)
        # ctrl_source: 0=JOINT_TARGET, 1=CTRL_DIRECT
        # to_newton_idx: for JOINT_TARGET: >=0 position DOF, -1 unmapped, <=-2 velocity (DOF = -(val+2))
        #                for CTRL_DIRECT: MJCF-order index into control.mujoco.ctrl
        mjc_actuator_ctrl_source_list: list[int] = []
        mjc_actuator_to_newton_idx_list: list[int] = []
        mjc_actuator_to_target_q_idx_list: list[int] = []
        # For BALL-joint actuators (both layouts), this selects which axis-angle component (0/1/2)
        # of the target to feed MuJoCo; -1 means "scalar passthrough" (all other actuators).
        mjc_actuator_to_target_q_axis_idx_list: list[int] = []
        mjc_actuator_to_newton_ball_jnt_list: list[int] = []

        # supported non-fixed joint types in MuJoCo (fixed joints are handled by nesting bodies)
        supported_joint_types = {
            JointType.FREE,
            JointType.BALL,
            JointType.PRISMATIC,
            JointType.REVOLUTE,
            JointType.D6,
        }

        geom_type_mapping = {
            GeoType.SPHERE: mujoco.mjtGeom.mjGEOM_SPHERE,
            GeoType.PLANE: mujoco.mjtGeom.mjGEOM_PLANE,
            GeoType.HFIELD: mujoco.mjtGeom.mjGEOM_HFIELD,
            GeoType.CAPSULE: mujoco.mjtGeom.mjGEOM_CAPSULE,
            GeoType.CYLINDER: mujoco.mjtGeom.mjGEOM_CYLINDER,
            GeoType.BOX: mujoco.mjtGeom.mjGEOM_BOX,
            GeoType.ELLIPSOID: mujoco.mjtGeom.mjGEOM_ELLIPSOID,
            GeoType.MESH: mujoco.mjtGeom.mjGEOM_MESH,
            GeoType.CONVEX_MESH: mujoco.mjtGeom.mjGEOM_MESH,
            GeoType.CONE: mujoco.mjtGeom.mjGEOM_MESH,
        }

        mj_bodies = [spec.worldbody]
        # mapping from Newton body id to MuJoCo body id
        body_mapping = {-1: 0}
        # mapping from Newton shape id to MuJoCo geom name
        shape_mapping = {}
        static_shape_bodies = {}
        # mapping from Newton shape id (sites) to MuJoCo site name
        site_mapping = {}
        # Store mapping from Newton joint index to MuJoCo joint name
        joint_mapping = {}
        # Store the scalar MuJoCo joint names for each Newton joint coordinate.
        joint_axis_mapping = {}
        # Store mapping from Newton body index to MuJoCo body name
        body_name_mapping = {}

        # ensure unique names
        body_name_counts = {}
        joint_names = {}

        if separate_worlds:
            # determine which shapes, bodies and joints belong to the first world
            # based on the body world indices: we pick objects from the first world and global shapes
            non_negatives = np.concatenate((body_world[body_world >= 0], particle_world[particle_world >= 0]))
            if len(non_negatives) > 0:
                first_world = np.min(non_negatives)
            else:
                first_world = -1
            selected_shapes = np.where((shape_world == first_world) | (shape_world < 0))[0].astype(np.int32)
            selected_bodies = np.where((body_world == first_world) | (body_world < 0))[0].astype(np.int32)
            selected_joints = np.where((joint_world == first_world) | (joint_world < 0))[0].astype(np.int32)
            if eq_constraint_world is None:
                selected_constraints = np.empty(0, dtype=np.int32)
            else:
                selected_constraints = np.where((eq_constraint_world == first_world) | (eq_constraint_world < 0))[
                    0
                ].astype(np.int32)
            selected_particles = np.flatnonzero(particle_world == first_world)
        else:
            # if we are not separating environments to worlds, we use all shapes, bodies, joints
            first_world = 0

            # if we are not separating worlds, we use all shapes, bodies, joints, constraints
            selected_shapes = np.arange(model.shape_count, dtype=np.int32)
            selected_bodies = np.arange(model.body_count, dtype=np.int32)
            selected_joints = np.arange(model.joint_count, dtype=np.int32)
            selected_constraints = np.arange(_equality_constraint_count(model), dtype=np.int32)
            selected_particles = np.arange(len(particle_world))

        selected_joint_mimics = np.asarray(
            [joint for joint in selected_joints if joint_mimic_joint[joint] >= 0], dtype=np.int32
        )

        # Joints outside articulations close loops; every other joint belongs to an articulation.
        unassigned = joint_articulation[selected_joints] == -1
        joints_unassigned = selected_joints[unassigned]
        joints_articulated = selected_joints[~unassigned]
        joints_loop = joints_unassigned.astype(np.int32)

        # MuJoCo reads a zero force range as unset and rejects a limited one, so an actuated ball
        # joint cannot express a zero effort limit. Only position and velocity targets create MuJoCo
        # actuators: EFFORT applies joint_f directly, and loop joints get no MuJoCo actuators.
        actuated_modes = {
            int(JointTargetMode.POSITION),
            int(JointTargetMode.VELOCITY),
            int(JointTargetMode.POSITION_VELOCITY),
        }
        loop_joints = {int(j) for j in joints_loop}
        joints_per_world = model.joint_count // model.world_count
        for j in np.flatnonzero(joint_type == int(JointType.BALL)):
            if (j % joints_per_world if separate_worlds else j) in loop_joints:
                continue
            for axis in range(3):
                dof = int(joint_qd_start[j]) + axis
                if int(joint_target_mode[dof]) in actuated_modes and joint_effort_limit[dof] == 0.0:
                    raise ValueError(
                        f"Joint '{model.joint_label[j]}' axis {axis} has joint_effort_limit=0, which cannot be "
                        "represented as a MuJoCo actuator force range. Set a positive effort limit, or use "
                        "JointTargetMode.NONE or EFFORT, which create no MuJoCo actuator."
                    )

        # Every selected body needs exactly one creation path before its shapes and state can be
        # converted: an articulation joint places its child, and an articulation may also start
        # from a parent that no joint places.
        articulated_parents = joint_parent[joints_articulated]
        instantiated_bodies = set(joint_child[joints_articulated].tolist())
        instantiated_bodies.update(articulated_parents[articulated_parents >= 0].tolist())
        missing_bodies = [int(body) for body in selected_bodies if int(body) not in instantiated_bodies]
        if missing_bodies:
            missing_body_set = set(missing_bodies)
            related_joints = [
                model.joint_label[int(joint)]
                for joint in joints_unassigned
                if int(joint_parent[joint]) in missing_body_set or int(joint_child[joint]) in missing_body_set
            ]
            missing_labels = [model.body_label[body] for body in missing_bodies]
            # Keep conversion errors readable for models with many disconnected bodies.
            if len(missing_labels) > 5:
                missing_labels = [*missing_labels[:5], "..."]
            if len(related_joints) > 5:
                related_joints = [*related_joints[:5], "..."]
            raise ValueError(
                "SolverMuJoCo cannot convert bodies that are outside articulations. "
                f"Bodies: {missing_labels}. Related joints: {related_joints}."
            )

        # sort joints topologically depth-first since this is the order that will also be used
        # for placing bodies in the MuJoCo model
        joints_simple = [(joint_parent[i], joint_child[i]) for i in joints_articulated]
        if len(joints_articulated) > 0:
            joint_order = topological_sort(joints_simple, use_dfs=True, custom_indices=joints_articulated)
        else:
            joint_order = np.empty(0, dtype=np.int32)
        if any(joint_order[i] != joints_articulated[i] for i in range(len(joints_simple))):
            warnings.warn(
                "Joint order is not in depth-first topological order while converting Newton model to MuJoCo, this may lead to diverging kinematics between MuJoCo and Newton.",
                NewtonWarning,
                stacklevel=2,
            )

        # Count the total joint coordinates without MuJoCo joints across all
        # worlds: loop joints here, massless kinematic roots once exported. When
        # separate_worlds=True, joints_loop is per-template so we multiply by
        # world_count; otherwise it already spans all worlds.
        joint_q_start_np = model.joint_q_start.numpy()
        loop_coord_count = 0
        for j in joints_loop:
            loop_coord_count += int(joint_q_start_np[j + 1]) - int(joint_q_start_np[j])
        if separate_worlds:
            self._total_unmapped_joint_coords = loop_coord_count * model.world_count
        else:
            self._total_unmapped_joint_coords = loop_coord_count

        selected_shapes_set = set(selected_shapes)
        mujoco_attrs = getattr(model, "mujoco", None)

        mujoco_pair_contact_shapes: set[int] = set()
        pair_count = model.custom_frequency_counts.get("mujoco:pair", 0)
        if mujoco_attrs is not None and pair_count > 0:
            pair_world_attr = getattr(mujoco_attrs, "pair_world", None)
            pair_geom1_attr = getattr(mujoco_attrs, "pair_geom1", None)
            pair_geom2_attr = getattr(mujoco_attrs, "pair_geom2", None)
            if pair_world_attr is not None and pair_geom1_attr is not None and pair_geom2_attr is not None:
                pair_world_np = pair_world_attr.numpy()
                pair_geom1_np = pair_geom1_attr.numpy()
                pair_geom2_np = pair_geom2_attr.numpy()
                pair_count = min(pair_count, len(pair_world_np), len(pair_geom1_np), len(pair_geom2_np))
                for pair_index in range(pair_count):
                    pair_world = int(pair_world_np[pair_index])
                    if pair_world != first_world and pair_world >= 0:
                        continue
                    for pair_shape in (int(pair_geom1_np[pair_index]), int(pair_geom2_np[pair_index])):
                        if pair_shape >= 0 and pair_shape in selected_shapes_set:
                            mujoco_pair_contact_shapes.add(pair_shape)

        # Compute shapes required by spatial tendons (sites, wrapping geoms, sidesites)
        # so they are not skipped when skip_visual_only_geoms=True or include_sites=False.
        # Only collect from template-world tendons to avoid inflating the count with
        # shape indices from other worlds.
        tendon_required_shapes: set[int] = set()
        if mujoco_attrs is not None:
            _wrap_shape = getattr(mujoco_attrs, "tendon_wrap_shape", None)
            _wrap_sidesite = getattr(mujoco_attrs, "tendon_wrap_sidesite", None)
            _wrap_adr = getattr(mujoco_attrs, "tendon_wrap_adr", None)
            _wrap_num = getattr(mujoco_attrs, "tendon_wrap_num", None)
            _tendon_world = getattr(mujoco_attrs, "tendon_world", None)
            if _wrap_shape is not None and _wrap_adr is not None and _wrap_num is not None:
                wrap_shape_np = _wrap_shape.numpy()
                wrap_sidesite_np = _wrap_sidesite.numpy() if _wrap_sidesite is not None else None
                wrap_adr_np = _wrap_adr.numpy()
                wrap_num_np = _wrap_num.numpy()
                tendon_world_np = _tendon_world.numpy() if _tendon_world is not None else None
                for ti in range(len(wrap_adr_np)):
                    tw = int(tendon_world_np[ti]) if tendon_world_np is not None else 0
                    if tw != first_world and tw >= 0:
                        continue
                    start = int(wrap_adr_np[ti])
                    num = int(wrap_num_np[ti])
                    for w in range(start, start + num):
                        if w < len(wrap_shape_np):
                            idx = int(wrap_shape_np[w])
                            if idx >= 0:
                                tendon_required_shapes.add(idx)
                            if wrap_sidesite_np is not None and w < len(wrap_sidesite_np):
                                ss = int(wrap_sidesite_np[w])
                                if ss >= 0:
                                    tendon_required_shapes.add(ss)

        if model._has_variant_rows and tendon_required_shapes:
            # MuJoCo compiles a wrapping geom's type once, which a variant selection can change.
            variant_row = model._shape_variant_row.numpy()
            if any(variant_row[s] and not shape_flags[s] & ShapeFlags.SITE for s in tendon_required_shapes):
                raise NotImplementedError("Spatial tendons cannot wrap around body variant shapes.")

        # Collect shapes required by actuators targeting sites so they are not
        # skipped when include_sites=False.  USD actuators may still carry
        # sentinel trnid/trntype at this point (resolved later from
        # actuator_target_label), so check labels too.
        # Restrict everything to the template world so cost is O(per-world
        # size) instead of O(world_count * per-world size), which dominated
        # solver init for large world counts.
        actuator_required_shapes: set[int] = set()
        if mujoco_attrs is not None:
            _act_trntype = getattr(mujoco_attrs, "actuator_trntype", None)
            _act_trnid = getattr(mujoco_attrs, "actuator_trnid", None)
            _act_target_label = getattr(mujoco_attrs, "actuator_target_label", None)
            _act_world = getattr(mujoco_attrs, "actuator_world", None)
            template_site_mask = (shape_flags[selected_shapes] & int(ShapeFlags.SITE)) != 0
            template_site_indices = selected_shapes[template_site_mask]
            site_shape_by_label = {model.shape_label[int(idx)]: int(idx) for idx in template_site_indices}
            if _act_trntype is not None and _act_trnid is not None:
                act_trntype_np = _act_trntype.numpy()
                act_trnid_np = _act_trnid.numpy()
                if _act_world is not None:
                    act_world_np = _act_world.numpy()
                    template_mask = (act_world_np == first_world) | (act_world_np < 0)
                else:
                    template_mask = np.ones(len(act_trntype_np), dtype=bool)
                # Vectorized: every template-world actuator with trntype==SITE
                # contributes its trnid as a required shape.
                site_trntype_mask = template_mask & (act_trntype_np == int(SolverMuJoCo.TrnType.SITE))
                trnid_targets = act_trnid_np[site_trntype_mask, 0]
                actuator_required_shapes.update(trnid_targets[trnid_targets >= 0].tolist())
                refsite_targets = act_trnid_np[site_trntype_mask, 1]
                actuator_required_shapes.update(refsite_targets[refsite_targets >= 0].tolist())
                slidercrank_mask = template_mask & (act_trntype_np == int(SolverMuJoCo.TrnType.SLIDERCRANK))
                trnid_targets = act_trnid_np[slidercrank_mask]
                actuator_required_shapes.update(trnid_targets[trnid_targets >= 0].tolist())
                # Vectorized: USD-deferred actuators reference sites by label.
                # Intersect template-world target labels with the site label
                # dict instead of iterating over every actuator.
                if isinstance(_act_target_label, list) and site_shape_by_label:
                    template_indices = np.flatnonzero(template_mask).tolist()
                    label_count = len(_act_target_label)
                    template_target_labels = {_act_target_label[ai] for ai in template_indices if ai < label_count}
                    for label in template_target_labels & site_shape_by_label.keys():
                        actuator_required_shapes.add(site_shape_by_label[label])

        # Shapes that collide only with particles are still needed as flex colliders.
        flex_collider_shapes: set[int] = set()
        if len(particle_world):
            flex_collider_shapes = set(np.flatnonzero(shape_flags & ShapeFlags.COLLIDE_PARTICLES).tolist())
        required_shapes = (
            tendon_required_shapes | actuator_required_shapes | mujoco_pair_contact_shapes | flex_collider_shapes
        )

        hfield_assets = {}
        shape_hfield_names = {}
        hfield_source_keys = {}
        hfield_asset_names = {}

        def hfield_asset_key(shape: int) -> tuple:
            """Return the MuJoCo heightfield size of a Newton heightfield shape and a key equal for equal assets."""
            hfield_src = model.shape_source[shape]
            # Convert Newton heightfield to MuJoCo format
            # MuJoCo size: (size_x, size_y, size_z, size_base) — all must be positive
            # Our data is normalized [0,1], height range = max_z - min_z
            # Preserve an authored base; native fields keep the legacy epsilon.
            # Shift the geom origin by min_z so the lowest point is at the right Z. The
            # shape's scale applies to hx, hy, min_z, and max_z alike.
            eps = 1e-4
            hfield_scale = shape_size[shape]
            mj_size_z = max((hfield_src.max_z - hfield_src.min_z) * hfield_scale[2], eps)
            mj_size_base = eps
            if shape_hfield_base is not None and shape_hfield_base[shape] >= 0.0:
                mj_size_base = float(shape_hfield_base[shape]) * hfield_scale[2]
            mj_size = (
                float(hfield_src.hx * hfield_scale[0]),
                float(hfield_src.hy * hfield_scale[1]),
                float(mj_size_z),
                float(mj_size_base),
            )
            # Key by current contents, not hash(): in-place edits of Heightfield.data
            # keep its cached hash. Worlds often share one source, so key each once.
            data_key = hfield_source_keys.get(id(hfield_src))
            if data_key is None:
                data_key = (hfield_src.nrow, hfield_src.ncol, hfield_src.data.tobytes())
                hfield_source_keys[id(hfield_src)] = data_key
            return mj_size, (data_key, mj_size)

        def add_hfield_asset(shape: int) -> str:
            """Register the MuJoCo heightfield of a Newton heightfield shape, sharing equal ones."""
            mj_size, key = hfield_asset_key(shape)
            name = hfield_asset_names.get(key)
            if name is None:
                hfield_src = model.shape_source[shape]
                name = f"{model.shape_label[shape].replace('/', '_')}_{shape}"
                params = {
                    "nrow": hfield_src.nrow,
                    "ncol": hfield_src.ncol,
                    "size": mj_size,
                    "userdata": hfield_src.data.flatten(),
                }
                spec.add_hfield(name=name, **params)
                hfield_assets[name] = params
                hfield_asset_names[key] = name
            shape_hfield_names[shape] = name
            return name

        shape_layout = None
        shape_world_mapping = {}
        export_body_shapes = model.body_shapes
        heterogeneous_geoms = False
        padded_shapes = False
        if separate_worlds and model.world_count > 1:
            shape_layout = build_shape_layout(
                model,
                skip_visual_only_geoms=skip_visual_only_geoms,
                include_sites=include_sites,
                required_shapes=required_shapes,
                match_collision_flags=self._use_mujoco_contacts and not disable_contacts,
            )
            selected_shapes = shape_layout.representative_shapes
            # Newton contacts in any world reach MuJoCo through the slot's geom.
            shape_flags = shape_flags.copy()
            shape_flags[selected_shapes[shape_layout.colliders]] |= int(ShapeFlags.COLLIDE_SHAPES)
            padded_shapes = shape_layout.has_missing_shapes
            heterogeneous_geoms = padded_shapes
            if not padded_shapes:
                mesh_columns = np.isin(shape_type[selected_shapes], (GeoType.MESH, GeoType.CONVEX_MESH))
                for shapes in shape_layout.world_shapes[:, mesh_columns].T:
                    source = model.shape_source[shapes[0]]
                    if all(model.shape_source[shape] is source for shape in shapes) and np.all(
                        shape_size[shapes] == shape_size[shapes[0]]
                    ):
                        continue
                    keys = {_mesh_scale_key(model.shape_source[shape], shape_size[shape]) for shape in shapes}
                    if len(keys) > 1:
                        heterogeneous_geoms = True
                        break
            if not heterogeneous_geoms:
                hfield_columns = shape_type[selected_shapes] == GeoType.HFIELD
                for shapes in shape_layout.world_shapes[:, hfield_columns].T:
                    if any(model.shape_source[shape] is None for shape in shapes):
                        continue
                    if len({hfield_asset_key(shape)[1] for shape in shapes}) > 1:
                        heterogeneous_geoms = True
                        break
            if not heterogeneous_geoms:
                # Cones are tessellated into meshes from their radius and half-height.
                cone_columns = shape_type[selected_shapes] == GeoType.CONE
                cone_sizes = shape_size[shape_layout.world_shapes[:, cone_columns], :2]
                heterogeneous_geoms = bool(np.any(cone_sizes != cone_sizes[:1]))
            if heterogeneous_geoms and self.use_mujoco_cpu:
                raise ValueError(
                    "Per-world mesh, heightfield, or cone assets with separate_worlds=True "
                    "require use_mujoco_cpu=False."
                )
            if padded_shapes and pair_count:
                raise ValueError("Differing mesh counts with explicit MuJoCo contact pairs are not supported.")
            selected_shapes_set = set(selected_shapes)
            shape_world_mapping = dict(zip(selected_shapes, shape_layout.world_shapes.T, strict=True))
            # Template pairs also bind the corresponding shapes in every other world.
            mujoco_pair_contact_shapes = {
                int(world_shape)
                for shape in mujoco_pair_contact_shapes
                for world_shape in shape_world_mapping.get(shape, (shape,))
                if world_shape >= 0
            }
            export_body_shapes = {}
            for shape, body in zip(selected_shapes, shape_layout.body_indices, strict=True):
                export_body_shapes.setdefault(int(body), []).append(int(shape))

        # find graph coloring of collision filter pairs
        # filter out shapes that are not colliding with anything
        collision_slots = np.flatnonzero(shape_flags[selected_shapes] & ShapeFlags.COLLIDE_SHAPES)
        colliding_shapes = selected_shapes[collision_slots]

        # number of shapes we are instantiating in MuJoCo (which will be replicated for the number of envs)
        colliding_shapes_per_world = len(colliding_shapes)

        # filter out non-colliding bodies using excludes
        body_filters = (
            []
            if heterogeneous_geoms
            else self._find_body_collision_filter_pairs(
                model,
                selected_bodies,
                colliding_shapes,
            )
        )

        # Reuse the original masks only when all shapes came from the same
        # add_mjcf() call and the masks already enforce every Newton filter.
        # Otherwise generate new masks from Newton's final allowed shape pairs.
        use_preserved_collision_masks = (
            not heterogeneous_geoms
            and shape_mjc_contype is not None
            and shape_mjc_conaffinity is not None
            and shape_mjc_collision_mask_domain is not None
            and np.all(shape_mjc_contype[colliding_shapes] != MUJOCO_COLLISION_MASK_UNSET)
            and np.all(shape_mjc_conaffinity[colliding_shapes] != MUJOCO_COLLISION_MASK_UNSET)
            and np.all(shape_mjc_collision_mask_domain[colliding_shapes] != MUJOCO_COLLISION_MASK_DOMAIN_UNSET)
            and np.unique(shape_mjc_collision_mask_domain[colliding_shapes]).shape[0] <= 1
            and self._masks_cover_collision_filters(
                model,
                colliding_shapes,
                shape_mjc_contype,
                shape_mjc_conaffinity,
                body_filters,
            )
        )
        compiled_masks = None
        compiled_collision_type = None
        compiled_collision_affinity = None
        shape_color = None
        restored_collision_pairs = []
        static_body_filters = []
        if heterogeneous_geoms:
            if self._use_mujoco_contacts and not disable_contacts:
                compiled_masks = compile_layout_collision_masks(model, shape_layout.select(collision_slots))
            else:
                compiled_collision_type = np.ones(model.shape_count, dtype=np.uint32)
                compiled_collision_affinity = np.ones(model.shape_count, dtype=np.uint32)
        elif not use_preserved_collision_masks:
            compiled_masks = self._compile_newton_collision_masks(model, colliding_shapes)
            if not compiled_masks.exact:
                # Groups alone often still fit in 32 bits; body excludes then carry the pair filters.
                group_masks = self._compile_group_collision_masks(model, colliding_shapes, body_filters)
                # Flexes need a mask bit of their own.
                if group_masks is not None and (group_masks.bit_count < 32 or len(selected_particles) == 0):
                    compiled_masks = group_masks
        if (
            compiled_masks is not None
            and not compiled_masks.exact
            and self._use_mujoco_contacts
            and not disable_contacts
            and not heterogeneous_geoms
        ):
            collision_layout = (
                shape_layout.select(collision_slots)
                if shape_layout is not None
                else ShapeLayout(
                    colliding_shapes,
                    colliding_shapes.reshape(1, -1),
                    model.shape_body.numpy()[colliding_shapes],
                    np.ones(len(colliding_shapes), dtype=bool),
                )
            )
            exceptions = compile_static_collision_exceptions(
                model, collision_layout, reserve_flex_bit=len(selected_particles) > 0
            )
            if exceptions is not None:
                contype, affinity, body_filters, static_body_filters, restored_collision_pairs = exceptions
                compiled_collision_type = np.zeros(model.shape_count, dtype=np.uint32)
                compiled_collision_affinity = np.zeros(model.shape_count, dtype=np.uint32)
                compiled_collision_type[colliding_shapes] = contype
                compiled_collision_affinity[colliding_shapes] = affinity
                compiled_masks = None
        if compiled_masks is not None:
            if compiled_masks.exact:
                compiled_collision_type = np.zeros(model.shape_count, dtype=np.uint32)
                compiled_collision_affinity = np.zeros(model.shape_count, dtype=np.uint32)
                compiled_collision_type[colliding_shapes] = compiled_masks.collision_type
                compiled_collision_affinity[colliding_shapes] = compiled_masks.collision_affinity
            else:
                shape_color = self._color_collision_shapes(
                    model,
                    colliding_shapes,
                    visualize_graph=False,
                    shape_labels=model.shape_label,
                )
                body_filters = self._find_body_collision_filter_pairs(
                    model,
                    selected_bodies,
                    colliding_shapes,
                    honor_collision_groups=True,
                )
        filtered_static_shapes = {shape for shape, _ in static_body_filters}

        mesh_export_cache = {}
        mesh_assets = {}
        shape_mesh_names = {}

        def register_mesh_asset(name: str, vertices: np.ndarray, indices: np.ndarray, maxhullvert: int) -> None:
            params = {
                "name": name,
                "uservert": vertices.flatten(),
                "userface": indices.flatten(),
                "maxhullvert": maxhullvert,
                "inertia": mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
            }
            spec.add_mesh(**params)
            mesh_assets[name] = params

        def add_mesh_asset(shape):
            mesh_src = model.shape_source[shape]
            size = shape_size[shape]
            key = _mesh_scale_key(mesh_src, size)
            mesh_export = mesh_export_cache.get(key)
            if mesh_export is None:
                vertices = mesh_src.vertices * size
                indices = mesh_src.indices.flatten()
                maxhullvert = mesh_src.maxhullvert
                extent_axis = vertices.max(axis=0) - vertices.min(axis=0)
                is_planar = _mujoco_mesh_vertices_are_planar(vertices, extent_axis)
                if is_planar:
                    vertices, indices, maxhullvert = _make_nonplanar_mujoco_mesh(
                        vertices, indices, maxhullvert, extent_axis
                    )
                name = f"newton_mesh_{len(mesh_assets)}"
                register_mesh_asset(name, vertices, indices, maxhullvert)
                mesh_export = (name, is_planar)
                mesh_export_cache[key] = mesh_export
            name, is_planar = mesh_export
            uses_mujoco_contacts = (
                bool(shape_flags[shape] & ShapeFlags.COLLIDE_SHAPES)
                and (
                    (
                        use_preserved_collision_masks
                        and bool(int(shape_mjc_contype[shape]) | int(shape_mjc_conaffinity[shape]))
                    )
                    or (not use_preserved_collision_masks and int(shape_collision_group[shape]) != 0)
                )
            ) or shape in mujoco_pair_contact_shapes
            if is_planar and self._use_mujoco_contacts and not disable_contacts and uses_mujoco_contacts:
                if self.use_mujoco_cpu:
                    hint = (
                        "Replace the mesh with a plane, box, or a mesh with thickness; "
                        "the MuJoCo CPU backend requires MuJoCo contacts."
                    )
                else:
                    hint = (
                        "Use use_mujoco_contacts=False so Newton's collision pipeline handles this mesh, "
                        "or replace it with a plane/box/thick mesh."
                    )
                raise ValueError(
                    f"MuJoCo contact generation does not support planar mesh collider "
                    f"{model.shape_label[shape]!r} (shape {shape}). {hint}"
                )
            shape_mesh_names[shape] = name
            return name

        cone_mesh_names = {}

        def add_cone_asset(shape: int) -> str:
            """Register the tessellated mesh of a Newton cone shape, sharing equal sizes."""
            radius, half_height = (float(v) for v in shape_size[shape][:2])
            name = cone_mesh_names.get((radius, half_height))
            if name is None:
                mesh_src = Mesh.create_cone(
                    radius,
                    half_height,
                    up_axis=Axis.Z,
                    compute_normals=False,
                    compute_uvs=False,
                    compute_inertia=False,
                )
                name = f"newton_cone_{shape}"
                register_mesh_asset(name, mesh_src.vertices, mesh_src.indices, mesh_src.maxhullvert)
                cone_mesh_names[(radius, half_height)] = name
            shape_mesh_names[shape] = name
            return name

        if heterogeneous_geoms:
            for shape in np.unique(shape_layout.world_shapes[shape_layout.world_shapes >= 0]):
                if shape_flags[shape] & ShapeFlags.SITE:
                    continue
                if shape_type[shape] in (GeoType.MESH, GeoType.CONVEX_MESH):
                    add_mesh_asset(int(shape))
                elif shape_type[shape] == GeoType.HFIELD and model.shape_source[shape] is not None:
                    add_hfield_asset(int(shape))
                elif shape_type[shape] == GeoType.CONE:
                    add_cone_asset(int(shape))

        # Only chains with no MuJoCo joints can carry planes. World and
        # mocap roots have no fixed child transform to update.
        zero_dof_body_joints: dict[int, int | None] = {-1: None}
        jointless_bodies: dict[int, int] = {}

        def add_geoms(newton_body_id: int):
            body = mj_bodies[body_mapping[newton_body_id]]
            shapes = export_body_shapes.get(newton_body_id)
            if not shapes:
                return
            for shape in shapes:
                if shape not in selected_shapes_set:
                    # skip shapes that are not selected for this world
                    continue
                # Skip visual-only geoms, but don't skip sites or shapes needed by
                # spatial tendons or actuators.
                is_site = shape_flags[shape] & ShapeFlags.SITE
                if skip_visual_only_geoms and not is_site and not (shape_flags[shape] & ShapeFlags.COLLIDE_SHAPES):
                    if shape not in required_shapes:
                        continue
                stype = shape_type[shape]
                name = f"{model.shape_label[shape]}_{shape}"

                if is_site:
                    if not include_sites and shape not in required_shapes:
                        continue

                    # Map unsupported site types to SPHERE
                    # MuJoCo sites only support: SPHERE, CAPSULE, CYLINDER, BOX
                    supported_site_types = {GeoType.SPHERE, GeoType.CAPSULE, GeoType.CYLINDER, GeoType.BOX}
                    site_geom_type = stype if stype in supported_site_types else GeoType.SPHERE

                    st = shape_transform[shape]
                    site_params = {
                        "type": geom_type_mapping[site_geom_type],
                        "name": name,
                        "pos": st[:3],
                        "quat": quat_to_mjc(st[3:]),
                    }

                    size = shape_size[shape]
                    # Ensure size is valid for the site type
                    if np.any(size > 0.0):
                        nonzero = size[size > 0.0][0]
                        size[size == 0.0] = nonzero
                        site_params["size"] = size
                    else:
                        site_params["size"] = [0.01, 0.01, 0.01]

                    if shape_flags[shape] & ShapeFlags.VISIBLE:
                        site_params["rgba"] = [0.0, 1.0, 0.0, 0.5]
                    else:
                        site_params["rgba"] = [0.0, 1.0, 0.0, 0.0]

                    body.add_site(**site_params)
                    site_mapping[shape] = name
                    continue

                if stype == GeoType.PLANE:
                    if newton_body_id not in zero_dof_body_joints:
                        raise ValueError(
                            f"Plane shape {model.shape_label[shape]!r} on body {model.body_label[newton_body_id]!r} "
                            "cannot be exported because the body's chain to the world contains MuJoCo joints. "
                            "Attach the plane to the world or a fixed body in a jointless chain. "
                            "A kinematic root exported as a mocap body is also supported (see kinematic_root_mode)."
                        )
                geom_params = {
                    "type": geom_type_mapping[stype],
                    "name": name,
                }
                st = shape_transform[shape]
                pos, quat = st[:3], quat_to_mjc(st[3:])
                if stype == GeoType.HFIELD:
                    # Retrieve heightfield source
                    hfield_src = model.shape_source[shape]
                    if hfield_src is None:
                        if wp.config.log_level <= wp.LOG_DEBUG:
                            logger.warning("Heightfield shape %s has no source data, skipping", shape)
                        continue

                    geom_params["hfieldname"] = add_hfield_asset(shape)
                    hfield_scale = shape_size[shape]

                    # Shift geom origin so data=0 maps to min_z, along the
                    # heightfield's own z axis. update_geom_properties_kernel
                    # re-applies the same shift whenever geom poses are synced.
                    tf = wp.transform(*st) * wp.transform(
                        wp.vec3(0.0, 0.0, hfield_src.min_z * hfield_scale[2]), wp.quat_identity()
                    )
                    pos, quat = tf.p, quat_to_mjc(tf.q)
                elif stype == GeoType.CONE:
                    geom_params["meshname"] = add_cone_asset(shape)
                elif stype == GeoType.MESH or stype == GeoType.CONVEX_MESH:
                    geom_params["meshname"] = add_mesh_asset(shape)
                geom_params["pos"] = pos
                geom_params["quat"] = quat
                size = shape_size[shape]
                if np.any(size > 0.0):
                    # duplicate nonzero entries at places where size is 0
                    nonzero = size[size > 0.0][0]
                    size[size == 0.0] = nonzero
                    geom_params["size"] = size
                else:
                    assert stype == GeoType.PLANE, "Only plane shapes are allowed to have a size of zero"
                    # planes are always infinite for collision purposes in mujoco
                    geom_params["size"] = [5.0, 5.0, 5.0]
                    # make ground plane blue in the MuJoCo viewer (only used for debugging)
                    geom_params["rgba"] = [0.0, 0.3, 0.6, 1.0]

                # encode collision filtering information
                if not (shape_flags[shape] & ShapeFlags.COLLIDE_SHAPES):
                    # Visual-only Newton shapes never participate in automatic
                    # MuJoCo contacts, even if source metadata carried masks.
                    geom_params["contype"] = 0
                    geom_params["conaffinity"] = 0
                elif use_preserved_collision_masks:
                    geom_params["contype"] = mujoco_mask_to_signed(int(shape_mjc_contype[shape]))
                    geom_params["conaffinity"] = mujoco_mask_to_signed(int(shape_mjc_conaffinity[shape]))
                elif compiled_collision_type is not None and compiled_collision_affinity is not None:
                    geom_params["contype"] = mujoco_mask_to_signed(int(compiled_collision_type[shape]))
                    geom_params["conaffinity"] = mujoco_mask_to_signed(int(compiled_collision_affinity[shape]))
                elif shape_collision_group[shape] == 0:
                    geom_params["contype"] = 0
                    geom_params["conaffinity"] = 0
                else:
                    color = shape_color[shape]
                    contype, conaffinity = self._collision_color_masks(int(color))
                    geom_params["contype"] = contype
                    geom_params["conaffinity"] = conaffinity

                # set friction from Newton shape materials
                mu = shape_mu[shape]
                torsional = shape_mu_torsional[shape]
                rolling = shape_mu_rolling[shape]
                if shape_rolling_without_torsion[shape]:
                    torsional = MJ_MINMU
                geom_params["friction"] = [
                    mu,
                    torsional,
                    rolling,
                ]

                # solref per mujoco.solref_mode. See docs/solvers/mujoco.rst
                # > "Shape-material contact stiffness and damping".
                solref_mode_for_shape = (
                    int(shape_mjc_solref_mode[shape]) if shape_mjc_solref_mode is not None else SOLREF_MODE_MJCF_DEFAULT
                )
                if solref_mode_for_shape == SOLREF_MODE_RAW and shape_mjc_solref is not None:
                    raw_solref = shape_mjc_solref[shape]
                    geom_params["solref"] = (float(raw_solref[0]), float(raw_solref[1]))
                else:
                    geom_params["solref"] = convert_solref(float(shape_ke[shape]), float(shape_kd[shape]), 1.0, 1.0)

                geom_params["condim"] = int(shape_condim[shape])
                if shape_geom_group is not None:
                    geom_params["group"] = shape_geom_group[shape]
                if shape_priority is not None:
                    geom_params["priority"] = shape_priority[shape]
                if shape_geom_solimp is not None:
                    geom_params["solimp"] = shape_geom_solimp[shape]
                geom_params["gap"] = float(shape_gap[shape])
                geom_params["margin"] = float(shape_margin[shape])

                geom_body = body
                if newton_body_id < 0 and shape in filtered_static_shapes:
                    body_name = f"__newton_static_shape_{shape}"
                    body_name_counts[body_name] = 1
                    geom_body = spec.worldbody.add_body(name=body_name)
                    # A proxy is a world shape, not an inertial body. Setting
                    # geom mass also survives MjSpec's zero-inertial XML omission.
                    geom_params["mass"] = 0.0
                    mj_bodies.append(geom_body)
                    static_shape_bodies[shape] = geom_body
                geom_body.add_geom(**geom_params)
                # store the geom name instead of assuming index
                shape_mapping[shape] = name

        # add static geoms attached to the worldbody
        add_geoms(-1)

        # Maps from Newton joint index (per-world/template) to MuJoCo DOF start index (per-world/template)
        # Only populated for template joints; in kernels, use joint_in_world to index
        joint_mjc_dof_start = np.full(len(selected_joints), -1, dtype=np.int32)
        joint_mjc_qpos_start = np.full(len(selected_joints), -1, dtype=np.int32)

        # Maps from Newton DOF index to MuJoCo joint index (first world only)
        # Needed because jnt_solimp/jnt_solref are per-joint (not per-DOF) in MuJoCo
        dof_to_mjc_joint = np.full(model.joint_dof_count // model.world_count, -1, dtype=np.int32)

        # This is needed for CTRL_DIRECT actuators targeting joints within combined Newton joints.
        mjc_joint_names: list[str] = []

        # Saved ranges and passive properties. The rebuild drops them, so re-attach after.
        # Key = (dof, is_position): position and velocity sub-actuators can have
        # different ranges.
        joint_target_ranges: dict[tuple[int, bool], dict[str, Any]] = {}
        joint_target_position_rows: dict[int, int] = {}
        if mujoco_attrs is not None and hasattr(mujoco_attrs, "actuator_trnid"):
            jt_count = model.custom_frequency_counts.get("mujoco:actuator", 0)
            jt_trnid = get_custom_attribute("actuator_trnid")
            jt_ctrl_source = get_custom_attribute("ctrl_source")
            jt_trntype = get_custom_attribute("actuator_trntype")
            jt_world = get_custom_attribute("actuator_world")
            jt_ctrl_type = get_custom_attribute("ctrl_type")
            jt_has_ctrlrange = get_custom_attribute("actuator_has_ctrlrange")
            jt_ctrlrange = get_custom_attribute("actuator_ctrlrange")
            jt_ctrllimited = get_custom_attribute("actuator_ctrllimited")
            jt_has_forcerange = get_custom_attribute("actuator_has_forcerange")
            jt_forcerange = get_custom_attribute("actuator_forcerange")
            jt_forcelimited = get_custom_attribute("actuator_forcelimited")
            jt_damping = get_custom_attribute("actuator_damping")
            jt_dampingpoly = get_custom_attribute("actuator_dampingpoly")
            jt_armature = get_custom_attribute("actuator_armature")
            jt_label = getattr(mujoco_attrs, "actuator_label", None)

            # Which sub-actuator a row feeds (as is_position): position->position only,
            # velocity->velocity only, unknown->both.
            BOTH_KINDS = (True, False)
            kinds_by_ctrl_type = {
                int(SolverMuJoCo.CtrlType.POSITION): (True,),
                int(SolverMuJoCo.CtrlType.VELOCITY): (False,),
            }

            def classify_joint_target_kinds(row: int) -> tuple[bool, ...]:
                if jt_ctrl_type is None:
                    return BOTH_KINDS
                return kinds_by_ctrl_type.get(int(jt_ctrl_type[row]), BOTH_KINDS)

            for row in range(jt_count):
                if jt_ctrl_source is None or int(jt_ctrl_source[row]) != int(SolverMuJoCo.CtrlSource.JOINT_TARGET):
                    continue
                if jt_trntype is not None and int(jt_trntype[row]) != int(SolverMuJoCo.TrnType.JOINT):
                    continue
                if jt_trnid is None:
                    continue
                dof = int(jt_trnid[row, 0])
                if dof < 0:
                    continue
                kinds = classify_joint_target_kinds(row)
                # Retain each world's actual source row for one-time damping resolution.
                if True in kinds:
                    joint_target_position_rows[dof] = row
                if jt_world is not None:
                    w = int(jt_world[row])
                    if w != first_world and w != -1:
                        continue
                raw_label = jt_label[row] if isinstance(jt_label, list) and row < len(jt_label) else ""
                info = {
                    "actuator_idx": row,
                    "label": str(raw_label).strip() if raw_label is not None else "",
                    "has_ctrlrange": bool(jt_has_ctrlrange[row]) if jt_has_ctrlrange is not None else False,
                    "ctrlrange": tuple(jt_ctrlrange[row]) if jt_ctrlrange is not None else None,
                    "ctrllimited": int(jt_ctrllimited[row]) if jt_ctrllimited is not None else None,
                    "has_forcerange": bool(jt_has_forcerange[row]) if jt_has_forcerange is not None else False,
                    "forcerange": tuple(jt_forcerange[row]) if jt_forcerange is not None else None,
                    "forcelimited": int(jt_forcelimited[row]) if jt_forcelimited is not None else None,
                    "damping": [
                        float(jt_damping[row]) if jt_damping is not None else 0.0,
                        *(jt_dampingpoly[row] if jt_dampingpoly is not None else (0.0, 0.0)),
                    ],
                    "armature": float(jt_armature[row]) if jt_armature is not None else 0.0,
                }
                for is_position in kinds:
                    joint_target_ranges[(dof, is_position)] = info

        used_jt_actuator_names: set[str] = {a.name for a in spec.actuators if a.name}

        def joint_target_actuator_kwargs(base: dict[str, Any], dof: int, is_position: bool) -> dict[str, Any]:
            """Merge the matching row's authored ranges, passive properties, and label onto a sub-actuator."""
            kwargs = dict(base)
            info = joint_target_ranges.get((dof, is_position))
            if info is None:
                return kwargs
            if info["label"]:
                kwargs["name"] = _unique_name(info["label"], used_jt_actuator_names)
            kwargs["damping"] = info["damping"]
            kwargs["armature"] = info["armature"]
            if info["ctrllimited"] is not None:
                kwargs["ctrllimited"] = info["ctrllimited"]
            if info["has_ctrlrange"] and info["ctrlrange"] is not None:
                kwargs["ctrlrange"] = info["ctrlrange"]
            if info["forcelimited"] is not None:
                kwargs["forcelimited"] = info["forcelimited"]
            if info["has_forcerange"] and info["forcerange"] is not None:
                kwargs["forcerange"] = info["forcerange"]
            return kwargs

        # Validate all worlds before compiling the template. Loop joints do not
        # become MuJoCo joints, so their unused ranges are excluded.
        invalid_dofs = np.flatnonzero(
            (joint_limit_lower > joint_limit_upper)
            | (joint_effort_limit < 0.0)
            | ((joint_limit_lower == joint_limit_upper) & ~np.isfinite(joint_limit_lower))
        )
        for dof in invalid_dofs:
            j = int(np.searchsorted(joint_qd_start, dof, side="right") - 1)
            template_joint = j % (model.joint_count // model.world_count) if separate_worlds else j
            if joint_type[j] not in (JointType.PRISMATIC, JointType.REVOLUTE, JointType.D6):
                continue
            if template_joint in joints_loop:
                continue
            lower, upper = float(joint_limit_lower[dof]), float(joint_limit_upper[dof])
            effort = float(joint_effort_limit[dof])
            label = model.joint_label[j]
            axis = int(dof - joint_qd_start[j])
            if lower > upper:
                raise ValueError(
                    f"Joint '{label}' axis {axis} has joint_limit_lower={lower} greater than "
                    f"joint_limit_upper={upper}. Set the lower limit at or below the upper limit."
                )
            if effort < 0.0:
                raise ValueError(
                    f"Joint '{label}' axis {axis} has joint_effort_limit={effort}. "
                    "Set the effort limit (USD drive maxForce) to a non-negative value."
                )
            raise ValueError(f"Joint '{label}' axis {axis} has non-finite equal joint limits: {lower}.")

        def scalar_joint_limits(j: int, dof: int) -> tuple[float, float, float]:
            """Provide non-empty compile-time ranges, restored by the initial model update."""
            lower, upper = float(joint_limit_lower[dof]), float(joint_limit_upper[dof])
            effort = float(joint_effort_limit[dof])
            if lower == upper:
                # MuJoCo rejects equal ranges only during compilation. Its runtime
                # limit constraints support them, as do Newton's model updates.
                # Scale with the saved value: MJCF stores six significant digits,
                # and MuJoCo adds the reference offset to the range.
                ref = float(joint_ref[dof]) if joint_ref is not None else 0.0
                padding = 1.0e-5 * max(1.0, abs(lower + ref))
                if target_filename:
                    axis = dof - int(joint_qd_start[j])
                    warnings.warn(
                        f"Joint '{model.joint_label[j]}' axis {axis} has equal joint limits ({lower}). "
                        "Saving a narrow MJCF range; simulation retains the authored limits.",
                        NewtonWarning,
                        stacklevel=_external_warning_stacklevel(),
                    )
                lower -= padding
                upper += padding
            if effort == 0.0:
                # Keep actuators and force limiting enabled so runtime effort-limit
                # updates work. notify_model_changed(ALL) restores the exact zero clamp.
                effort = 1.0
            return lower, upper, effort

        # need to keep track of current dof and joint counts to make the indexing above correct
        num_dofs = 0
        num_qpos = 0
        num_mjc_joints = 0

        def add_body_from_joint(j: int, *, mocap: bool | None):
            parent, child = int(joint_parent[j]), int(joint_child[j])
            child_is_kinematic = (int(body_flags[child]) & int(BodyFlags.KINEMATIC)) != 0
            if mocap is None:
                mocap = child_is_kinematic
            if child in body_mapping:
                raise ValueError(f"Body {child} already exists in the mapping")

            body_mapping[child] = len(mj_bodies)

            j_type = int(joint_type[j])
            # Compute body transform for the MjSpec body pos/quat.
            # A free joint body's initial world pose is stored directly in body_q.
            child_xform = wp.transform(*joint_child_xform[j])
            if j_type == JointType.FREE:
                bq = body_q[child]
                tf = wp.transform(bq[:3], bq[3:])
            else:
                tf = wp.transform(*joint_parent_xform[j])
                tf = tf * wp.transform_inverse(child_xform)

            # ensure unique body name
            name = model.body_label[child].replace("/", "_")
            if name not in body_name_counts:
                body_name_counts[name] = 1
            else:
                while name in body_name_counts:
                    body_name_counts[name] += 1
                    name = f"{name}_{body_name_counts[name]}"
            body_name_mapping[child] = name  # store the final de-duplicated name

            inertia = body_inertia[child]
            mass = body_mass[child]
            # Always pass Newton's inertial: without one MuJoCo re-derives mass
            # from the geoms at its own default density.
            body_kwargs = {"name": name, "pos": tf.p, "quat": quat_to_mjc(tf.q), "mocap": mocap}
            # The compact simple-body qM layout cannot hold runtime COM or inertia-frame edits.
            body_kwargs["simple"] = 0
            if body_gravcomp is not None and body_gravcomp[child] != 0.0:
                body_kwargs["gravcomp"] = float(body_gravcomp[child])
            if body_sleep_policy is not None and body_sleep_policy[child] != self.SleepPolicy.AUTO:
                body_kwargs["sleep"] = int(body_sleep_policy[child])
            if mass > 0.0:
                body_kwargs["mass"] = mass
                body_kwargs["ipos"] = body_com[child, :]
                inertia = _mujoco_accepted_inertia(inertia)
                if inertia[0, 1] == 0.0 and inertia[0, 2] == 0.0 and inertia[1, 2] == 0.0:
                    body_kwargs["inertia"] = [inertia[0, 0], inertia[1, 1], inertia[2, 2]]
                else:
                    body_kwargs["fullinertia"] = [
                        inertia[0, 0],
                        inertia[1, 1],
                        inertia[2, 2],
                        inertia[0, 1],
                        inertia[0, 2],
                        inertia[1, 2],
                    ]
            else:
                # MuJoCo rejects a zero fullinertia but accepts a zero diagonal.
                body_kwargs["mass"] = 0.0
                body_kwargs["inertia"] = [0.0, 0.0, 0.0]
            body_kwargs["explicitinertial"] = True
            body = mj_bodies[body_mapping[parent]].add_body(**body_kwargs)
            mj_bodies.append(body)
            return body, parent, child, child_is_kinematic, j_type, child_xform

        # Add articulation joints.
        joints_with_bodies = joint_order
        # MuJoCo cannot add constraints to a compiled model, so roots that may turn
        # kinematic later need their (inactive) weld now.
        kinematic_weld_roots = []
        template_bodies = model.body_count // model.world_count

        def any_world(mask: np.ndarray) -> np.ndarray:
            return mask[: template_bodies * model.world_count].reshape(model.world_count, -1).any(axis=0)

        # The inertia update kernel decomposes every body's inertia, massless ones included.
        if not np.isfinite(body_inertia).all():
            non_finite = np.flatnonzero(~np.isfinite(body_inertia).all(axis=(1, 2)))
            raise ValueError(f"Bodies {non_finite.tolist()} have a non-finite inertia.")

        # MuJoCo rejects movable bodies without mass and inertia, unless a body
        # welded to them has both. Such a massless body can never be dynamic,
        # so a massless kinematic root is driven like a fixed root: as a mocap
        # body without DOFs.
        has_mass = _has_mass_and_inertia(body_mass, body_inertia, model.world_count, template_bodies)
        weld_group = np.arange(template_bodies)
        for j in joint_order:
            parent = int(joint_parent[j])
            if parent >= 0 and joint_dof_dim[j][0] + joint_dof_dim[j][1] == 0:
                weld_group[int(joint_child[j]) % template_bodies] = weld_group[parent % template_bodies]
        group_has_mass = np.zeros_like(has_mass)
        np.logical_or.at(group_has_mass.T, weld_group, has_mass.T)
        world_massless = ~group_has_mass[:, weld_group]
        body_massless = world_massless.any(axis=0)
        body_mixed_mass = body_massless & ~world_massless.all(axis=0)
        body_kinematic = any_world((body_flags & int(BodyFlags.KINEMATIC)) != 0)
        # Only contact friction gets a mocap root's velocity, so "mocap" skips roots that a joint, constraint,
        # tendon or actuator couples to another body.
        mocap_mode_root = ~any_world((body_flags & int(BodyFlags.KINEMATIC)) == 0)
        if self._kinematic_root_mode == "weld" and not self._kinematic_root_mode_omitted:
            mocap_mode_root[:] = False
        if mocap_mode_root.any():
            coupled = np.zeros(template_bodies, dtype=bool)

            def couple(bodies):
                bodies = np.asarray(bodies, dtype=np.int64).ravel()
                coupled[bodies[bodies >= 0] % template_bodies] = True

            def valid(indices, count):
                # The export warns about and skips invalid references.
                indices = np.asarray(indices, dtype=np.int64).ravel()
                return indices[(indices >= 0) & (indices < count)]

            def couple_joints(joints):
                couple(joint_child[valid(joints, len(joint_child))])

            couple(joint_parent[joints_loop])
            couple(joint_child[joints_loop])
            if len(selected_constraints):
                couple(eq_constraint_body1[selected_constraints])
                couple(eq_constraint_body2[selected_constraints])
                couple_joints(eq_constraint_joint1[selected_constraints])
                couple_joints(eq_constraint_joint2[selected_constraints])
            couple_joints(selected_joint_mimics)
            couple_joints(joint_mimic_joint[selected_joint_mimics])
            tendon_joint = get_custom_attribute("tendon_joint")
            if tendon_joint is not None:
                couple_joints(tendon_joint)
            shape_body = model.shape_body.numpy()
            for name in ("tendon_wrap_shape", "tendon_wrap_sidesite"):
                wrap_shape = get_custom_attribute(name)
                if wrap_shape is not None:
                    couple(shape_body[valid(wrap_shape, len(shape_body))])
            trnid, trntype = get_custom_attribute("actuator_trnid"), get_custom_attribute("actuator_trntype")
            if trnid is not None and trntype is not None:
                # A site actuator measured against a second site couples the bodies of both.
                relative = np.isin(trntype, (int(self.TrnType.SITE), int(self.TrnType.SLIDERCRANK))) & (
                    trnid[:, 1] >= 0
                )
                couple(shape_body[valid(trnid[relative], len(shape_body))])
                if relative.any():
                    # USD rows name their site by label instead.
                    labels = getattr(mujoco_attrs, "actuator_target_label", None) or ()
                    shape_index = {label: shape for shape, label in enumerate(model.shape_label)}
                    sites = [shape_index[labels[i]] for i in np.flatnonzero(relative) if labels[i] in shape_index]
                    couple(shape_body[sites])
            springdamper = get_custom_attribute("dof_springdamper")
            if springdamper is not None:
                # An imported springdamper is resolved against the inertia of its MuJoCo DOF.
                dofs = np.flatnonzero(np.all(springdamper > 0.0, axis=1))
                couple_joints(np.searchsorted(joint_qd_start, dofs, side="right") - 1)
            for j in joint_order[::-1]:
                parent = int(joint_parent[j])
                if parent >= 0 and (
                    coupled[int(joint_child[j]) % template_bodies] or joint_dof_dim[j][0] + joint_dof_dim[j][1] > 0
                ):
                    coupled[parent % template_bodies] = True
            mocap_mode_root &= ~coupled
        if self._kinematic_root_mode == "weld":
            # Movable kinematic roots: "mocap" exports those with mass without a weld, and gives the contacts of the
            # massless ones, mocap bodies in either mode, the root's velocity. A massless root changes only if it, or
            # a body fixed to it, has a colliding shape.
            movable_roots = {
                int(joint_child[j]) % template_bodies
                for j in joints_with_bodies
                if int(joint_parent[j]) == -1 and joint_dof_dim[j][0] + joint_dof_dim[j][1] > 0
            }
            massless = {b for b in movable_roots if body_kinematic[b] and body_massless[b]}
            colliding_body = model.shape_body.numpy()[(shape_flags & int(ShapeFlags.COLLIDE_SHAPES)) != 0]
            colliding_body = colliding_body[
                (colliding_body >= 0) & (colliding_body < template_bodies * model.world_count)
            ]
            group_collides = np.zeros(template_bodies, dtype=bool)
            group_collides[weld_group[colliding_body % template_bodies]] = True
            self._mocap_default_welded_roots = sum(bool(mocap_mode_root[b]) for b in movable_roots - massless)
            self._mocap_default_mocap_roots = sum(bool(group_collides[weld_group[b]]) for b in massless)
            mocap_mode_root[:] = False
        kinematic_mocap_root_joints = []
        for j in joints_with_bodies:
            parent = int(joint_parent[j])
            j_type = int(joint_type[j])
            # Articulated fixed roots remain mocap bodies because Newton can
            # update their root transform at runtime. Fully-locked D6 roots
            # (e.g. imported from a generic USD PhysicsJoint) are equivalent;
            # without mocap they would be baked at the template world's pose
            # for every world.
            is_fixed_root = parent == -1 and (
                j_type == JointType.FIXED or (j_type == JointType.D6 and joint_dof_dim[j][0] + joint_dof_dim[j][1] == 0)
            )
            template_child = int(joint_child[j]) % template_bodies
            is_mocap_mode_root = parent == -1 and not is_fixed_root and mocap_mode_root[template_child]
            is_kinematic_mocap_root = is_mocap_mode_root or (
                parent == -1 and not is_fixed_root and body_kinematic[template_child] and body_massless[template_child]
            )
            if is_kinematic_mocap_root and body_mixed_mass[template_child] and not is_mocap_mode_root:
                raise ValueError(
                    f"Body {model.body_label[int(joint_child[j])]!r} is kinematic without mass or inertia in some "
                    "worlds but not in others. SolverMuJoCo drives such a root as a MuJoCo mocap body in every world; "
                    "give it mass and inertia in every world or in none."
                )
            body, parent, child, child_is_kinematic, j_type, child_xform = add_body_from_joint(
                int(j), mocap=is_fixed_root or is_kinematic_mocap_root
            )
            if is_kinematic_mocap_root:
                kinematic_mocap_root_joints.append(int(j))
                worlds = model.world_count if separate_worlds else 1
                self._total_unmapped_joint_coords += worlds * int(joint_q_start_np[j + 1] - joint_q_start_np[j])
                zero_dof_body_joints[child] = None
                add_geoms(child)
                continue
            if (
                parent == -1
                and not is_fixed_root
                and (self._kinematic_switchable_roots or body_kinematic[template_child])
            ):
                kinematic_weld_roots.append((int(j), body, child_is_kinematic, bool(body_kinematic[template_child])))
            joint_pos = child_xform.p
            joint_rot = child_xform.q

            # add joint
            qd_start = joint_qd_start[j]
            name = model.joint_label[j].replace("/", "_")
            if name not in joint_names:
                joint_names[name] = 1
            else:
                while name in joint_names:
                    joint_names[name] += 1
                    name = f"{name}_{joint_names[name]}"

            # Store mapping from Newton joint index to MuJoCo joint name
            joint_mapping[j] = name

            joint_mjc_dof_start[j] = num_dofs
            joint_mjc_qpos_start[j] = num_qpos
            first_mjc_joint = num_mjc_joints

            if j_type == JointType.FREE:
                if parent != -1:
                    warnings.warn(
                        f"Free joint '{model.joint_label[j]}' has parent body {parent} instead of the world (-1). "
                        "SolverMuJoCo requires free joints to attach directly to the world; "
                        "MuJoCo will reject this model at compile time.",
                        NewtonWarning,
                        stacklevel=2,
                    )
                free_params = {
                    "name": name,
                    "type": mujoco.mjtJoint.mjJNT_FREE,
                    "limited": False,
                    "armature": joint_armature[qd_start],
                    "frictionloss": joint_friction[qd_start],
                }
                if joint_stiffness is not None:
                    free_params["stiffness"] = float(joint_stiffness[qd_start])
                if joint_damping is not None:
                    free_params["damping"] = float(joint_damping[qd_start])
                if joint_actgravcomp is not None:
                    free_params["actgravcomp"] = bool(joint_actgravcomp[qd_start])
                if joint_dof_solref is not None:
                    free_params["solref_friction"] = joint_dof_solref[qd_start]
                if joint_dof_solimp is not None:
                    free_params["solimp_friction"] = joint_dof_solimp[qd_start]
                body.add_joint(**free_params)
                mjc_joint_names.append(name)
                for i in range(6):
                    dof_to_mjc_joint[qd_start + i] = num_mjc_joints
                num_dofs += 6
                num_qpos += 7
                num_mjc_joints += 1
                for i in range(6):
                    if joint_target_mode[qd_start + i] != int(JointTargetMode.NONE):
                        warnings.warn(
                            f"Free joint '{model.joint_label[j]}' has a non-NONE joint_target_mode but "
                            "SolverMuJoCo cannot create actuators on free joints. "
                            "Drive targets (joint_target_ke, joint_target_kd, joint_target_q) are silently ignored. "
                            "Apply the desired wrench directly via Control.joint_f instead.",
                            NewtonWarning,
                            stacklevel=2,
                        )
                        break
            elif j_type == JointType.BALL:
                ball_params = {
                    "name": name,
                    "type": mujoco.mjtJoint.mjJNT_BALL,
                    "axis": wp.quat_rotate(joint_rot, wp.vec3(1.0, 0.0, 0.0)),
                    "pos": joint_pos,
                    "limited": False,
                    "armature": joint_armature[qd_start],
                    "frictionloss": joint_friction[qd_start],
                }
                if joint_stiffness is not None:
                    ball_params["stiffness"] = float(joint_stiffness[qd_start])
                if joint_damping is not None:
                    ball_params["damping"] = float(joint_damping[qd_start])
                body.add_joint(**ball_params)
                mjc_joint_names.append(name)
                # For ball joints, all 3 DOFs map to the same MuJoCo joint
                for i in range(3):
                    dof_to_mjc_joint[qd_start + i] = num_mjc_joints
                num_dofs += 3
                num_qpos += 4
                num_mjc_joints += 1
                # Add actuators for the ball joint using per-DOF arrays
                tq_start = int(joint_target_q_start[j])
                for i in range(3):
                    ai = qd_start + i
                    mode = joint_target_mode[ai]

                    if mode != int(JointTargetMode.NONE):
                        kp = joint_target_ke[ai]
                        kd = joint_target_kd[ai]
                        effort_limit = joint_effort_limit[ai]
                        args = {}
                        args.update(actuator_args)
                        args["gear"] = [0.0] * 6
                        args["gear"][i] = 1.0
                        args["forcerange"] = [-effort_limit, effort_limit]

                        template_dof = ai
                        # Ball targets share one quaternion base per joint;
                        # the kernel converts it to angular component i.
                        template_target_q = tq_start
                        template_target_q_axis = i
                        if mode == JointTargetMode.POSITION:
                            args["gainprm"] = [kp, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                            args["biasprm"] = [0, -kp, -kd, 0, 0, 0, 0, 0, 0, 0]
                            # A ball joint's authored range lives on a single source row
                            # (keyed by the joint base DOF); apply it to every axis actuator.
                            spec.add_actuator(target=name, **joint_target_actuator_kwargs(args, qd_start, True))
                            axis_to_actuator[ai, 0] = actuator_count
                            mjc_actuator_ctrl_source_list.append(0)  # JOINT_TARGET
                            mjc_actuator_to_newton_idx_list.append(template_dof)  # positive = position
                            mjc_actuator_to_target_q_idx_list.append(template_target_q)
                            mjc_actuator_to_target_q_axis_idx_list.append(template_target_q_axis)
                            mjc_actuator_to_newton_ball_jnt_list.append(int(j))
                            actuator_count += 1
                        elif mode == JointTargetMode.POSITION_VELOCITY:
                            args["gainprm"] = [kp, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                            args["biasprm"] = [0, -kp, 0, 0, 0, 0, 0, 0, 0, 0]
                            spec.add_actuator(target=name, **joint_target_actuator_kwargs(args, qd_start, True))
                            axis_to_actuator[ai, 0] = actuator_count
                            mjc_actuator_ctrl_source_list.append(0)  # JOINT_TARGET
                            mjc_actuator_to_newton_idx_list.append(template_dof)  # positive = position
                            mjc_actuator_to_target_q_idx_list.append(template_target_q)
                            mjc_actuator_to_target_q_axis_idx_list.append(template_target_q_axis)
                            mjc_actuator_to_newton_ball_jnt_list.append(int(j))
                            actuator_count += 1

                        if mode in (JointTargetMode.VELOCITY, JointTargetMode.POSITION_VELOCITY):
                            args["gainprm"] = [kd, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                            args["biasprm"] = [0, 0, -kd, 0, 0, 0, 0, 0, 0, 0]
                            spec.add_actuator(target=name, **joint_target_actuator_kwargs(args, qd_start, False))
                            axis_to_actuator[ai, 1] = actuator_count
                            mjc_actuator_ctrl_source_list.append(0)  # JOINT_TARGET
                            mjc_actuator_to_newton_idx_list.append(-(template_dof + 2))  # negative = velocity
                            # target_q_idx for ball velocity points at the coord-indexed q_start
                            # of the ball's quaternion in joint_q (for reading the current r).
                            mjc_actuator_to_target_q_idx_list.append(int(joint_q_start[j]))
                            mjc_actuator_to_target_q_axis_idx_list.append(i)
                            mjc_actuator_to_newton_ball_jnt_list.append(int(j))
                            actuator_count += 1
            elif j_type in supported_joint_types:
                lin_axis_count, ang_axis_count = joint_dof_dim[j]
                multi_axis_joint = lin_axis_count + ang_axis_count > 1
                joint_axis_mapping[j] = []
                num_dofs += lin_axis_count + ang_axis_count
                num_qpos += lin_axis_count + ang_axis_count

                tq_start = int(joint_target_q_start[j])

                # linear dofs
                for i in range(lin_axis_count):
                    ai = qd_start + i

                    axis = wp.quat_rotate(joint_rot, wp.vec3(*joint_axis[ai]))

                    joint_params = {
                        "armature": joint_armature[qd_start + i],
                        "pos": joint_pos,
                    }
                    # Set friction
                    joint_params["frictionloss"] = joint_friction[ai]
                    # Set margin if available
                    if joint_dof_limit_margin is not None:
                        joint_params["margin"] = joint_dof_limit_margin[ai]
                    if joint_stiffness is not None:
                        joint_params["stiffness"] = float(joint_stiffness[ai])
                    if joint_damping is not None:
                        joint_params["damping"] = float(joint_damping[ai])
                    if joint_actgravcomp is not None:
                        joint_params["actgravcomp"] = bool(joint_actgravcomp[ai])
                    lower, upper, effort_limit = scalar_joint_limits(int(j), int(ai))
                    if lower <= -MAXVAL and upper >= MAXVAL:
                        joint_params["limited"] = False
                    else:
                        joint_params["limited"] = True

                    # Newton limits are relative to the authored pose;
                    # MuJoCo's jnt_range is absolute qpos, so shift by ref.
                    dof_ref_value = float(joint_ref[ai]) if joint_ref is not None else 0.0
                    # Keep the range available for runtime limit enablement.
                    joint_params["range"] = (lower + dof_ref_value, upper + dof_ref_value)
                    if joint_params["limited"] and joint_has_raw_limit_solref(ai):
                        # RAW solref_limit values are authored MuJoCo data and
                        # must survive the spec → ``MjModel`` → save_to_mjcf
                        # round-trip. ``SOLREF_MODE_FORCE_SPACE`` and
                        # ``SOLREF_MODE_MJCF_DEFAULT`` joints intentionally omit
                        # the spec-side seed so MuJoCo's compile-time default
                        # ``(0.02, 1.0)`` is used until
                        # ``_update_solref_from_invweight0`` rescales
                        # ``jnt_solref`` post-compilation (issue #2009 review
                        # item I6); skipping the seed also keeps ``save_to_mjcf``
                        # idempotent — re-imported FORCE_SPACE joints recover
                        # the same MJCF_DEFAULT state instead of being frozen
                        # into RAW by a derived solreflimit serialisation.
                        joint_params["solref_limit"] = joint_solref_limit[ai]
                    if joint_solimp_limit is not None:
                        joint_params["solimp_limit"] = joint_solimp_limit[ai]
                    if joint_dof_solref is not None:
                        joint_params["solref_friction"] = joint_dof_solref[ai]
                    if joint_dof_solimp is not None:
                        joint_params["solimp_friction"] = joint_dof_solimp[ai]
                    # Use actfrcrange to clamp total actuator force (P+D sum) on this joint
                    joint_params["actfrclimited"] = True
                    joint_params["actfrcrange"] = (-effort_limit, effort_limit)

                    joint_params["springref"] = joint_rest_q[joint_q_start[j] + i] + (
                        joint_ref[ai] if joint_ref is not None else 0.0
                    )
                    if joint_ref is not None:
                        joint_params["ref"] = joint_ref[ai]

                    axname = name
                    if multi_axis_joint:
                        axname += "_lin"
                    if lin_axis_count > 1:
                        axname += str(i)
                    body.add_joint(
                        name=axname,
                        type=mujoco.mjtJoint.mjJNT_SLIDE,
                        axis=axis,
                        **joint_params,
                    )
                    mjc_joint_names.append(axname)
                    joint_axis_mapping[j].append(axname)
                    # Map this DOF to the current MuJoCo joint index
                    dof_to_mjc_joint[ai] = num_mjc_joints
                    num_mjc_joints += 1

                    mode = joint_target_mode[ai]
                    if mode != int(JointTargetMode.NONE):
                        kp = joint_target_ke[ai]
                        kd = joint_target_kd[ai]

                        template_dof = ai
                        template_target_q = tq_start + i
                        # Scalar slot (PRISMATIC/REVOLUTE/D6 axis) — no quaternion conversion.
                        # Without authored sub-actuator ranges, one actuator applies kp and kd. Native MuJoCo
                        # keeps the pair: it rejects a ctrl above mjMAXVAL, which kp * target_q can reach.
                        combine_pd = (
                            not self.use_mujoco_cpu
                            and mode == JointTargetMode.POSITION_VELOCITY
                            and (ai, True) not in joint_target_ranges
                            and (ai, False) not in joint_target_ranges
                        )
                        if mode == JointTargetMode.POSITION:
                            actuator_args["gainprm"] = [kp, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                            actuator_args["biasprm"] = [0, -kp, -kd, 0, 0, 0, 0, 0, 0, 0]
                            spec.add_actuator(target=axname, **joint_target_actuator_kwargs(actuator_args, ai, True))
                            axis_to_actuator[ai, 0] = actuator_count
                            mjc_actuator_ctrl_source_list.append(0)  # JOINT_TARGET
                            mjc_actuator_to_newton_idx_list.append(template_dof)  # positive = position
                            mjc_actuator_to_target_q_idx_list.append(template_target_q)
                            mjc_actuator_to_target_q_axis_idx_list.append(-1)
                            mjc_actuator_to_newton_ball_jnt_list.append(-1)
                            actuator_count += 1
                        elif combine_pd:
                            # ctrl is the force kp * target_q + kd * target_qd (see apply_mjc_control_func).
                            actuator_args["gainprm"] = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                            actuator_args["biasprm"] = [0, -kp, -kd, 0, 0, 0, 0, 0, 0, 0]
                            spec.add_actuator(target=axname, **actuator_args)
                            axis_to_actuator[ai, 0] = actuator_count
                            axis_to_actuator[ai, 1] = actuator_count
                            mjc_actuator_ctrl_source_list.append(0)  # JOINT_TARGET
                            mjc_actuator_to_newton_idx_list.append(template_dof)  # positive = position
                            mjc_actuator_to_target_q_idx_list.append(template_target_q)
                            mjc_actuator_to_target_q_axis_idx_list.append(int(TARGET_AXIS_SCALAR_PD))
                            mjc_actuator_to_newton_ball_jnt_list.append(-1)
                            actuator_count += 1
                        elif mode == JointTargetMode.POSITION_VELOCITY:
                            actuator_args["gainprm"] = [kp, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                            actuator_args["biasprm"] = [0, -kp, 0, 0, 0, 0, 0, 0, 0, 0]
                            spec.add_actuator(target=axname, **joint_target_actuator_kwargs(actuator_args, ai, True))
                            axis_to_actuator[ai, 0] = actuator_count
                            mjc_actuator_ctrl_source_list.append(0)  # JOINT_TARGET
                            mjc_actuator_to_newton_idx_list.append(template_dof)  # positive = position
                            mjc_actuator_to_target_q_idx_list.append(template_target_q)
                            mjc_actuator_to_target_q_axis_idx_list.append(-1)
                            mjc_actuator_to_newton_ball_jnt_list.append(-1)
                            actuator_count += 1

                        if mode == JointTargetMode.VELOCITY or (
                            mode == JointTargetMode.POSITION_VELOCITY and not combine_pd
                        ):
                            actuator_args["gainprm"] = [kd, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                            actuator_args["biasprm"] = [0, 0, -kd, 0, 0, 0, 0, 0, 0, 0]
                            spec.add_actuator(target=axname, **joint_target_actuator_kwargs(actuator_args, ai, False))
                            axis_to_actuator[ai, 1] = actuator_count
                            mjc_actuator_ctrl_source_list.append(0)  # JOINT_TARGET
                            mjc_actuator_to_newton_idx_list.append(-(template_dof + 2))  # negative = velocity
                            mjc_actuator_to_target_q_idx_list.append(-1)
                            mjc_actuator_to_target_q_axis_idx_list.append(-1)
                            mjc_actuator_to_newton_ball_jnt_list.append(-1)
                            actuator_count += 1

                # angular dofs
                for i in range(lin_axis_count, lin_axis_count + ang_axis_count):
                    ai = qd_start + i

                    axis = wp.quat_rotate(joint_rot, wp.vec3(*joint_axis[ai]))

                    joint_params = {
                        "armature": joint_armature[qd_start + i],
                        "pos": joint_pos,
                    }
                    # Set friction
                    joint_params["frictionloss"] = joint_friction[ai]
                    # Set margin if available
                    if joint_dof_limit_margin is not None:
                        joint_params["margin"] = joint_dof_limit_margin[ai]
                    if joint_stiffness is not None:
                        joint_params["stiffness"] = float(joint_stiffness[ai])
                    if joint_damping is not None:
                        joint_params["damping"] = float(joint_damping[ai])
                    if joint_actgravcomp is not None:
                        joint_params["actgravcomp"] = bool(joint_actgravcomp[ai])
                    lower, upper, effort_limit = scalar_joint_limits(int(j), int(ai))
                    if lower <= -MAXVAL and upper >= MAXVAL:
                        joint_params["limited"] = False
                    else:
                        joint_params["limited"] = True

                    # Newton limits are relative to the authored pose;
                    # MuJoCo's jnt_range is absolute qpos, so shift by ref.
                    dof_ref_value = float(joint_ref[ai]) if joint_ref is not None else 0.0
                    # Keep the range available for runtime limit enablement.
                    joint_params["range"] = (np.rad2deg(lower + dof_ref_value), np.rad2deg(upper + dof_ref_value))
                    if joint_params["limited"] and joint_has_raw_limit_solref(ai):
                        # See the matching block above for the linear-DOF
                        # joint type: only ``SOLREF_MODE_RAW`` joints seed the
                        # spec so ``save_to_mjcf`` does not freeze
                        # ``SOLREF_MODE_FORCE_SPACE`` joints into a re-import
                        # that loses the Newton force-space semantics
                        # (issue #2009 review item I6).
                        joint_params["solref_limit"] = joint_solref_limit[ai]
                    if joint_solimp_limit is not None:
                        joint_params["solimp_limit"] = joint_solimp_limit[ai]
                    if joint_dof_solref is not None:
                        joint_params["solref_friction"] = joint_dof_solref[ai]
                    if joint_dof_solimp is not None:
                        joint_params["solimp_friction"] = joint_dof_solimp[ai]
                    # Use actfrcrange to clamp total actuator force (P+D sum) on this joint
                    joint_params["actfrclimited"] = True
                    joint_params["actfrcrange"] = (-effort_limit, effort_limit)

                    joint_params["springref"] = np.rad2deg(
                        joint_rest_q[joint_q_start[j] + i] + (joint_ref[ai] if joint_ref is not None else 0.0)
                    )
                    if joint_ref is not None:
                        joint_params["ref"] = np.rad2deg(joint_ref[ai])

                    axname = name
                    if multi_axis_joint:
                        axname += "_ang"
                    if ang_axis_count > 1:
                        axname += str(i - lin_axis_count)
                    body.add_joint(
                        name=axname,
                        type=mujoco.mjtJoint.mjJNT_HINGE,
                        axis=axis,
                        **joint_params,
                    )
                    mjc_joint_names.append(axname)
                    joint_axis_mapping[j].append(axname)
                    # Map this DOF to the current MuJoCo joint index
                    dof_to_mjc_joint[ai] = num_mjc_joints
                    num_mjc_joints += 1

                    mode = joint_target_mode[ai]
                    if mode != int(JointTargetMode.NONE):
                        kp = joint_target_ke[ai]
                        kd = joint_target_kd[ai]

                        template_dof = ai
                        template_target_q = tq_start + i
                        # Scalar slot (REVOLUTE/D6 angular axis) — no quaternion conversion.
                        # Without authored sub-actuator ranges, one actuator applies kp and kd. Native MuJoCo
                        # keeps the pair: it rejects a ctrl above mjMAXVAL, which kp * target_q can reach.
                        combine_pd = (
                            not self.use_mujoco_cpu
                            and mode == JointTargetMode.POSITION_VELOCITY
                            and (ai, True) not in joint_target_ranges
                            and (ai, False) not in joint_target_ranges
                        )
                        if mode == JointTargetMode.POSITION:
                            actuator_args["gainprm"] = [kp, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                            actuator_args["biasprm"] = [0, -kp, -kd, 0, 0, 0, 0, 0, 0, 0]
                            spec.add_actuator(target=axname, **joint_target_actuator_kwargs(actuator_args, ai, True))
                            axis_to_actuator[ai, 0] = actuator_count
                            mjc_actuator_ctrl_source_list.append(0)  # JOINT_TARGET
                            mjc_actuator_to_newton_idx_list.append(template_dof)  # positive = position
                            mjc_actuator_to_target_q_idx_list.append(template_target_q)
                            mjc_actuator_to_target_q_axis_idx_list.append(-1)
                            mjc_actuator_to_newton_ball_jnt_list.append(-1)
                            actuator_count += 1
                        elif combine_pd:
                            # ctrl is the force kp * target_q + kd * target_qd (see apply_mjc_control_func).
                            actuator_args["gainprm"] = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                            actuator_args["biasprm"] = [0, -kp, -kd, 0, 0, 0, 0, 0, 0, 0]
                            spec.add_actuator(target=axname, **actuator_args)
                            axis_to_actuator[ai, 0] = actuator_count
                            axis_to_actuator[ai, 1] = actuator_count
                            mjc_actuator_ctrl_source_list.append(0)  # JOINT_TARGET
                            mjc_actuator_to_newton_idx_list.append(template_dof)  # positive = position
                            mjc_actuator_to_target_q_idx_list.append(template_target_q)
                            mjc_actuator_to_target_q_axis_idx_list.append(int(TARGET_AXIS_SCALAR_PD))
                            mjc_actuator_to_newton_ball_jnt_list.append(-1)
                            actuator_count += 1
                        elif mode == JointTargetMode.POSITION_VELOCITY:
                            actuator_args["gainprm"] = [kp, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                            actuator_args["biasprm"] = [0, -kp, 0, 0, 0, 0, 0, 0, 0, 0]
                            spec.add_actuator(target=axname, **joint_target_actuator_kwargs(actuator_args, ai, True))
                            axis_to_actuator[ai, 0] = actuator_count
                            mjc_actuator_ctrl_source_list.append(0)  # JOINT_TARGET
                            mjc_actuator_to_newton_idx_list.append(template_dof)  # positive = position
                            mjc_actuator_to_target_q_idx_list.append(template_target_q)
                            mjc_actuator_to_target_q_axis_idx_list.append(-1)
                            mjc_actuator_to_newton_ball_jnt_list.append(-1)
                            actuator_count += 1

                        if mode == JointTargetMode.VELOCITY or (
                            mode == JointTargetMode.POSITION_VELOCITY and not combine_pd
                        ):
                            actuator_args["gainprm"] = [kd, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                            actuator_args["biasprm"] = [0, 0, -kd, 0, 0, 0, 0, 0, 0, 0]
                            spec.add_actuator(target=axname, **joint_target_actuator_kwargs(actuator_args, ai, False))
                            axis_to_actuator[ai, 1] = actuator_count
                            mjc_actuator_ctrl_source_list.append(0)  # JOINT_TARGET
                            mjc_actuator_to_newton_idx_list.append(-(template_dof + 2))  # negative = velocity
                            mjc_actuator_to_target_q_idx_list.append(-1)
                            mjc_actuator_to_target_q_axis_idx_list.append(-1)
                            mjc_actuator_to_newton_ball_jnt_list.append(-1)
                            actuator_count += 1

                        # Note: MuJoCo general actuators are handled separately via custom attributes

            elif j_type != JointType.FIXED:
                raise NotImplementedError(f"Joint type {j_type} is not supported yet")

            if is_fixed_root:
                zero_dof_body_joints[child] = None
            elif num_mjc_joints == first_mjc_joint:
                jointless_bodies[child] = int(j)
                if parent in zero_dof_body_joints:
                    zero_dof_body_joints[child] = int(j)
            add_geoms(child)

        def get_body_name(body_idx: int) -> str:
            """Get body name; every negative index is the world, as in the pose kernels."""
            if body_idx < 0:
                return "world"
            target_name = body_name_mapping.get(body_idx)
            if target_name is None:
                target_name = model.body_label[body_idx].replace("/", "_")
                if wp.config.log_level <= wp.LOG_DEBUG:
                    logger.warning(
                        "MuJoCo equality constraint references body %s not present in the MuJoCo export.", body_idx
                    )
            return target_name

        def get_eq_target_kind(i: int) -> int:
            if eq_constraint_target_kind is None:
                return int(MjcEqualityTargetKind.NONE)
            return int(eq_constraint_target_kind[i])

        def get_eq_target(i: int) -> int:
            if eq_constraint_target is None:
                return -1
            return int(eq_constraint_target[i])

        def get_eq_objtype(i: int, fallback: int) -> int:
            if eq_constraint_objtype is None:
                return fallback
            objtype = int(eq_constraint_objtype[i])
            return fallback if objtype < 0 else objtype

        def get_joint_equality_endpoint(i: int, endpoint: int, joint: int, dofs: np.ndarray | None) -> str:
            dof = int(dofs[i]) if dofs is not None else -1
            # An omitted joint2 fixes joint1 to the polynomial's constant term.
            if joint < 0:
                if dof >= 0:
                    raise ValueError(f"Joint equality {i} endpoint {endpoint} selects DoF {dof} but has no joint.")
                return ""
            if joint_type[joint] in (JointType.BALL, JointType.FREE):
                kind = "ball" if joint_type[joint] == JointType.BALL else "free"
                raise ValueError(
                    f"Joint equality {i} endpoint {endpoint} targets {kind} joint '{model.joint_label[joint]}'; "
                    "MuJoCo joint equalities require a scalar hinge or slide joint. "
                    "For MJCF hinge endpoints, disable convert_3d_hinge_to_ball_joints."
                )
            if dof >= 0:
                first_dof = int(joint_qd_start[joint])
                if not first_dof <= dof < first_dof + int(joint_dof_dim[joint].sum()):
                    raise ValueError(
                        f"Joint equality {i} endpoint {endpoint} selects DoF {dof}, which does not belong to "
                        f"joint '{model.joint_label[joint]}'."
                    )
                mjc_joint = dof_to_mjc_joint[dof] if dof < len(dof_to_mjc_joint) else -1
                if mjc_joint < 0:
                    raise ValueError(f"Joint equality {i} endpoint {endpoint} DoF {dof} has no MuJoCo joint.")
                return mjc_joint_names[mjc_joint]
            if len(joint_axis_mapping.get(joint, ())) > 1:
                raise ValueError(
                    f"Joint equality {i} endpoint {endpoint} targets joint '{model.joint_label[joint]}', which "
                    f"MuJoCo represents as several scalar joints; set "
                    f"mujoco:equality_constraint_joint{endpoint}_dof to select one DoF."
                )
            return joint_mapping.get(joint, model.joint_label[joint].replace("/", "_"))

        def add_body_equality(i: int):
            objtype = get_eq_objtype(i, MJC_OBJ_BODY)
            if objtype == MJC_OBJ_BODY:
                return spec.add_equality(objtype=mujoco.mjtObj.mjOBJ_BODY)
            return spec.add_equality()

        eq_constraint_label = getattr(mujoco_attrs, "equality_constraint_label", None) if mujoco_attrs else None
        used_equality_names: set[str] = {e.name for e in spec.equalities if e.name}

        def assign_equality_name(eq: Any, constraint_idx: int) -> None:
            if not isinstance(eq_constraint_label, list) or constraint_idx >= len(eq_constraint_label):
                return
            raw_label = eq_constraint_label[constraint_idx]
            if raw_label is None:
                return
            eq_label = str(raw_label).strip()
            if not eq_label:
                return
            eq.name = _unique_name(eq_label, used_equality_names)

        mjc_eq_to_newton_eq_dict = {}
        converted_loop_joint_targets = set()
        # Tendon equalities are added once the MuJoCo tendon names are known.
        tendon_constraints = []
        for i in selected_constraints:
            constraint_type = eq_constraint_type[i]
            target_kind = get_eq_target_kind(i)
            target = get_eq_target(i)
            if target_kind == int(MjcEqualityTargetKind.JOINT) and target >= 0:
                converted_loop_joint_targets.add(target)

            if constraint_type == _EqType.CONNECT:
                self.has_connect_constraints = True
                eq = add_body_equality(i)
                eq.type = mujoco.mjtEq.mjEQ_CONNECT
                eq.active = eq_constraint_enabled[i]
                eq.name1 = get_body_name(eq_constraint_body1[i])
                eq.name2 = get_body_name(eq_constraint_body2[i])
                eq.data[0:3] = eq_constraint_anchor[i]
                if eq_constraint_solref is not None:
                    eq.solref = eq_constraint_solref[i]
                if eq_constraint_solimp is not None:
                    eq.solimp = eq_constraint_solimp[i]

            elif constraint_type == _EqType.JOINT:
                eq = spec.add_equality()
                eq.type = mujoco.mjtEq.mjEQ_JOINT
                eq.active = eq_constraint_enabled[i]
                eq.name1 = get_joint_equality_endpoint(i, 1, int(eq_constraint_joint1[i]), eq_constraint_joint1_dof)
                eq.name2 = get_joint_equality_endpoint(i, 2, int(eq_constraint_joint2[i]), eq_constraint_joint2_dof)
                eq.data[0:5] = eq_constraint_polycoef[i]
                if eq_constraint_solref is not None:
                    eq.solref = eq_constraint_solref[i]
                if eq_constraint_solimp is not None:
                    eq.solimp = eq_constraint_solimp[i]

            elif constraint_type == _EqType.WELD:
                eq = add_body_equality(i)
                eq.type = mujoco.mjtEq.mjEQ_WELD
                eq.active = eq_constraint_enabled[i]
                eq.name1 = get_body_name(eq_constraint_body1[i])
                eq.name2 = get_body_name(eq_constraint_body2[i])
                cns_relpose = wp.transform(*eq_constraint_relpose[i])
                eq.data[0:3] = eq_constraint_anchor[i]
                eq.data[3:6] = wp.transform_get_translation(cns_relpose)
                eq.data[6:10] = quat_to_mjc(wp.transform_get_rotation(cns_relpose))
                eq.data[10] = eq_constraint_torquescale[i]
                if eq_constraint_solref is not None:
                    eq.solref = eq_constraint_solref[i]
                if eq_constraint_solimp is not None:
                    eq.solimp = eq_constraint_solimp[i]
            elif constraint_type == _EqType.TENDON:
                tendon_constraints.append(i)
                continue
            else:
                continue

            assign_equality_name(eq, i)
            mjc_eq_to_newton_eq_dict[eq.id] = i

        # add equality constraints for joints that are excluded from the articulation
        # (the UsdPhysics way of defining loop closures)
        mjc_eq_to_newton_jnt = {}
        jnt_connect_hinge_side = {}  # mjc_eq_id -> side along the hinge axis (-1/+1) of revolute CONNECT rows
        for j in joints_loop:
            if int(j) in converted_loop_joint_targets:
                continue

            j_type = int(joint_type[j])
            parent_name = get_body_name(joint_parent[j])
            child_name = get_body_name(joint_child[j])
            lin_count, ang_count = joint_dof_dim[j]

            if j_type == JointType.FIXED:
                # Fixed loop joint → weld constraint (constrains all 6 DOFs).
                # MuJoCo reads a WELD's anchor in body2's frame (unlike a
                # CONNECT's, which is on body1), so take the joint frame from
                # the child side. Leave data[3:10] (relpose) at zero
                # so that spec.compile() auto-computes it from the body positions
                # at compile time.  Manual relpose computation is fragile because
                # the joint xforms define anchor offsets in body-local frames
                # while the WELD relpose is measured in body2's local frame —
                # these differ whenever the anchor is not at the body origin.
                # Note: WELD entries are intentionally NOT added to
                # mjc_eq_to_newton_jnt so that CONNECT-specific kernels skip
                # them and do not overwrite the WELD relpose data.
                eq = spec.add_equality(objtype=mujoco.mjtObj.mjOBJ_BODY)
                eq.type = mujoco.mjtEq.mjEQ_WELD
                eq.active = True
                eq.name1 = parent_name
                eq.name2 = child_name
                eq.data[0:3] = joint_child_xform[j][:3]
            elif lin_count == 0 and ang_count == 1:
                # Single-hinge loop joint (revolute): 2x CONNECT at non-coincident
                # points along the hinge axis constrains 5 DOFs (3 trans + 2 rot),
                # leaving exactly 1 rotational DOF around the axis.
                parent_anchor = joint_parent_xform[j][:3]
                parent_xform_tf = wp.transform(*joint_parent_xform[j])
                qd_start = joint_qd_start[j]
                hinge_axis_local = wp.vec3(*joint_axis[qd_start])
                # Rotate axis into the parent body frame (anchor data[0:3] is
                # in the parent body frame, so the offset must be too).
                hinge_axis = wp.quat_rotate(parent_xform_tf.q, hinge_axis_local)

                self.has_jnt_connect_constraints = True

                # Center the pair on the joint anchor: a one-sided pair takes a
                # load through the pin on one row only and twists the joint.
                for side in (-1, 1):
                    anchor = list(hinge_connect_anchor(wp.vec3(*parent_anchor), side, hinge_axis))
                    eq = spec.add_equality(objtype=mujoco.mjtObj.mjOBJ_BODY)
                    eq.type = mujoco.mjtEq.mjEQ_CONNECT
                    eq.active = True
                    eq.name1 = parent_name
                    eq.name2 = child_name
                    eq.data[0:3] = anchor
                    mjc_eq_to_newton_jnt[eq.id] = j
                    jnt_connect_hinge_side[eq.id] = side

            elif lin_count == 0 and ang_count == 3:
                # Ball loop joint: 1x CONNECT constrains 3 translational
                # DOFs, leaving all 3 rotational DOFs free.
                eq = spec.add_equality(objtype=mujoco.mjtObj.mjOBJ_BODY)
                eq.type = mujoco.mjtEq.mjEQ_CONNECT
                eq.active = True
                eq.name1 = parent_name
                eq.name2 = child_name
                eq.data[0:3] = joint_parent_xform[j][:3]
                mjc_eq_to_newton_jnt[eq.id] = j
                self.has_jnt_connect_constraints = True
            else:
                warnings.warn(
                    f"Loop joint {j} (type {JointType(j_type).name}, "
                    f"{lin_count} linear + {ang_count} angular DOFs) "
                    f"has no supported MuJoCo equality constraint mapping. "
                    f"Skipping loop closure for this joint.",
                    NewtonWarning,
                    stacklevel=2,
                )
                continue

        # add joint-owned mimics as mjEQ_JOINT equality constraints
        mjc_eq_to_newton_joint_mimic_dict = {}
        for follower_joint in selected_joint_mimics:
            reference_joint = int(joint_mimic_joint[follower_joint])
            follower_names = joint_axis_mapping.get(follower_joint)
            reference_names = joint_axis_mapping.get(reference_joint)
            if follower_names is None or reference_names is None:
                warnings.warn(
                    f"Skipping mimic joint {follower_joint}: MuJoCo joint equalities only support "
                    "joints represented by scalar slide or hinge coordinates.",
                    NewtonWarning,
                    stacklevel=2,
                )
                continue

            for follower_name, reference_name in zip(follower_names, reference_names, strict=True):
                eq = spec.add_equality()
                eq.type = mujoco.mjtEq.mjEQ_JOINT
                eq.active = True
                eq.name1 = follower_name
                eq.name2 = reference_name
                eq.data[0] = float(joint_mimic_coeffs[follower_joint, 0])
                eq.data[1] = float(joint_mimic_coeffs[follower_joint, 1])
                mjc_eq_to_newton_joint_mimic_dict[eq.id] = int(follower_joint)
                eq.data[2] = 0.0
                eq.data[3] = 0.0
                eq.data[4] = 0.0

        # Count non-colliding geoms that were kept because spatial tendons or flexes require them
        tendon_extra_geoms = sum(
            1
            for s in tendon_required_shapes | flex_collider_shapes
            if s in selected_shapes_set
            and not (shape_flags[s] & ShapeFlags.SITE)
            and not (shape_flags[s] & ShapeFlags.COLLIDE_SHAPES)
        )
        if skip_visual_only_geoms and len(spec.geoms) != colliding_shapes_per_world + tendon_extra_geoms:
            raise ValueError(
                "The number of geoms in the MuJoCo model does not match the number of colliding shapes in the Newton model."
            )

        if len(spec.bodies) != len(selected_bodies) + len(static_shape_bodies) + 1:
            raise ValueError(
                "The number of bodies in the MuJoCo model does not match the number of selected bodies in the Newton model. "
                "Make sure each body belongs to an articulation."
            )

        # Newton's filter pairs decide which bodies may touch: MuJoCo's own parent-child rule (a
        # body's weld group against its parent's) stays off, and the body pairs Newton filters are
        # exported as excludes, which also hold when one body is static. A per-world mesh layout
        # exports no excludes; its per-slot masks carry the same pairs.
        spec.option.disableflags = spec.option.disableflags | int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
        # ``spec.bodies`` rebuilds the body list on each access; read the names once.
        for b1, b2 in body_filters:
            mb1, mb2 = body_mapping[b1], body_mapping[b2]
            spec.add_exclude(bodyname1=mj_bodies[mb1].name, bodyname2=mj_bodies[mb2].name)
        for shape, body in static_body_filters:
            spec.add_exclude(
                bodyname1=static_shape_bodies[shape].name,
                bodyname2=mj_bodies[body_mapping[body]].name,
            )

        # add explicit contact pairs from custom attributes
        mjc_pair_entries = self._init_pairs(model, spec, shape_mapping, first_world)
        authored_pairs = {tuple(sorted((int(pair_geom1_np[i]), int(pair_geom2_np[i])))) for _, i in mjc_pair_entries}
        shape_owners = (
            dict(zip(collision_layout.representative_shapes, collision_layout.body_indices, strict=True))
            if restored_collision_pairs
            else {}
        )
        weld_roots = {}

        def contact_weld(shape: int):
            owner = int(shape_owners[shape])
            body = static_shape_bodies.get(shape, mj_bodies[0]) if owner < 0 else mj_bodies[body_mapping[owner]]
            if body.name not in weld_roots:
                current = body
                while current.parent is not None and not current.joints and not current.mocap:
                    current = current.parent
                weld_roots[body.name] = (current.name, bool(current.joints))
            return weld_roots[body.name]

        generated_pair_entries = []
        for shape_a, shape_b in restored_collision_pairs:
            if tuple(sorted((shape_a, shape_b))) in authored_pairs:
                continue
            weld_a, weld_b = contact_weld(shape_a), contact_weld(shape_b)
            # MuJoCo also suppresses automatic contacts between two DOF-less
            # weld roots, including a mocap body and the world.
            if weld_a[0] == weld_b[0] or not (weld_a[1] or weld_b[1]):
                continue
            generated_pair_entries.append(
                spec.add_pair(geomname1=shape_mapping[shape_a], geomname2=shape_mapping[shape_b])
            )

        particle_bodies = self._init_flexes(model, spec, shape_mapping, selected_particles)

        selected_tendons, mjc_tendon_names = self._init_tendons(
            model,
            spec,
            joint_mapping,
            shape_mapping,
            site_mapping,
            first_world,
            joint_axis_mapping=joint_axis_mapping,
        )

        tendon_name_mapping = dict(zip(selected_tendons, mjc_tendon_names, strict=True))
        tendon_name_mapping[-1] = ""  # omitted tendon2
        for i in tendon_constraints:
            t1_name = tendon_name_mapping.get(int(eq_constraint_tendon1[i]))
            t2_name = tendon_name_mapping.get(int(eq_constraint_tendon2[i]))
            if not t1_name or t2_name is None:
                warnings.warn(
                    f"Skipping tendon equality constraint {i}: its tendons are not in the MuJoCo export.",
                    NewtonWarning,
                    stacklevel=2,
                )
                continue
            eq = spec.add_equality()
            eq.type = mujoco.mjtEq.mjEQ_TENDON
            eq.active = eq_constraint_enabled[i]
            eq.name1 = t1_name
            eq.name2 = t2_name
            eq.data[0:5] = eq_constraint_polycoef[i]
            if eq_constraint_solref is not None:
                eq.solref = eq_constraint_solref[i]
            if eq_constraint_solimp is not None:
                eq.solimp = eq_constraint_solimp[i]
            assign_equality_name(eq, i)
            mjc_eq_to_newton_eq_dict[eq.id] = i

        # Process MuJoCo general actuators (motor, general, etc.) from custom attributes
        actuator_count += self._init_actuators(
            model,
            spec,
            first_world,
            actuator_args,
            mjc_actuator_ctrl_source_list,
            mjc_actuator_to_newton_idx_list,
            mjc_actuator_to_target_q_idx_list,
            mjc_actuator_to_target_q_axis_idx_list,
            mjc_actuator_to_newton_ball_jnt_list,
            dof_to_mjc_joint,
            mjc_joint_names,
            selected_tendons,
            mjc_tendon_names,
            body_name_mapping,
            site_mapping,
        )

        actuator_custom_attr_idx = np.full(len(mjc_actuator_ctrl_source_list), -1, dtype=np.int32)
        for actuator, (ctrl_source, newton_idx) in enumerate(
            zip(mjc_actuator_ctrl_source_list, mjc_actuator_to_newton_idx_list, strict=True)
        ):
            if ctrl_source == int(SolverMuJoCo.CtrlSource.JOINT_TARGET):
                is_position = newton_idx >= 0
                dof = newton_idx if is_position else -(newton_idx + 2)
                ball_joint = mjc_actuator_to_newton_ball_jnt_list[actuator]
                if ball_joint >= 0:
                    dof = int(joint_qd_start[ball_joint])
                info = joint_target_ranges.get((dof, is_position))
                if info is not None:
                    actuator_custom_attr_idx[actuator] = info["actuator_idx"]
            elif newton_idx >= 0:
                actuator_custom_attr_idx[actuator] = newton_idx

        # Convert actuator mapping lists to warp arrays
        if mjc_actuator_ctrl_source_list:
            self.mjc_actuator_ctrl_source = wp.array(
                np.array(mjc_actuator_ctrl_source_list, dtype=np.int32),
                dtype=wp.int32,
                device=model.device,
            )
            self.mjc_actuator_to_newton_idx = wp.array(
                np.array(mjc_actuator_to_newton_idx_list, dtype=np.int32),
                dtype=wp.int32,
                device=model.device,
            )
            self.mjc_actuator_to_newton_target_q_idx = wp.array(
                np.array(mjc_actuator_to_target_q_idx_list, dtype=np.int32),
                dtype=wp.int32,
                device=model.device,
            )
            self.mjc_actuator_to_target_q_axis_idx = wp.array(
                np.array(mjc_actuator_to_target_q_axis_idx_list, dtype=np.int32),
                dtype=wp.int32,
                device=model.device,
            )
            self.mjc_actuator_to_newton_ball_jnt = wp.array(
                np.array(mjc_actuator_to_newton_ball_jnt_list, dtype=np.int32),
                dtype=wp.int32,
                device=model.device,
            )
            self.mjc_actuator_to_newton_actuator_idx = wp.array(
                actuator_custom_attr_idx,
                dtype=wp.int32,
                device=model.device,
            )
            # Global and unmapped (-1) rows are the same in every world.
            actuator_rows = np.tile(actuator_custom_attr_idx, (model.world_count if separate_worlds else 1, 1))
            actuator_world = get_custom_attribute("actuator_world")
            if len(actuator_rows) > 1 and actuator_world is not None:
                world_rows = np.flatnonzero(actuator_world >= 0)
                world_rows = world_rows[np.argsort(actuator_world[world_rows], kind="stable")]
                world_rows = world_rows.reshape(len(actuator_rows), -1)
                rank = np.zeros(len(actuator_world), dtype=np.int32)
                rank[world_rows] = np.arange(world_rows.shape[1])
                per_world = actuator_custom_attr_idx >= 0
                per_world[per_world] = actuator_world[actuator_custom_attr_idx[per_world]] >= 0
                actuator_rows[:, per_world] = world_rows[:, rank[actuator_custom_attr_idx[per_world]]]
            self.mjc_actuator_to_newton_actuator = wp.array(actuator_rows, dtype=wp.int32, device=model.device)
            # Ball actuators follow joint_effort_limit in each world unless that world authored the force range.
            ball = np.asarray(mjc_actuator_to_newton_ball_jnt_list) >= 0
            actuator_effort_limited = np.zeros_like(actuator_rows)
            actuator_effort_limited[:, ball] = 1
            has_forcerange = get_custom_attribute("actuator_has_forcerange")
            authored = ball & (actuator_custom_attr_idx >= 0)
            if has_forcerange is not None:
                actuator_effort_limited[:, authored] = has_forcerange[actuator_rows[:, authored]] == 0
        else:
            self.mjc_actuator_ctrl_source = None
            self.mjc_actuator_to_newton_idx = None
            self.mjc_actuator_to_newton_target_q_idx = None
            self.mjc_actuator_to_target_q_axis_idx = None
            self.mjc_actuator_to_newton_ball_jnt = None
            self.mjc_actuator_to_newton_actuator_idx = None
            self.mjc_actuator_to_newton_actuator = None
            self._mjc_actuator_effort_limited = None

        # MuJoCo has no prescribed DOFs. A weld to the world without stiffness or damping
        # locks a kinematic root's acceleration, so it keeps the velocity pushed from Newton.
        # _set_const_0 makes the weld and contacts treat the root as immovable.
        kinematic_welds = []
        for _, root_body, is_kinematic, _ in kinematic_weld_roots:
            eq = spec.add_equality(objtype=mujoco.mjtObj.mjOBJ_BODY)
            eq.type = mujoco.mjtEq.mjEQ_WELD
            eq.active = is_kinematic
            eq.name1 = root_body.name
            eq.data[0:11] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            eq.solref = (0.0, 0.0)
            kinematic_welds.append(eq)

        with warnings.catch_warnings():
            # MuJoCo's check does not count stretch elasticity, so elastic flexes without bending trip it.
            warnings.filterwarnings(
                "ignore", message=r".*is not rigid and has no equality constraints or passive forces"
            )
            self.mj_model = spec.compile()
        generated_pair_ids = np.asarray([pair.id for pair in generated_pair_entries], dtype=np.int32)
        if len(generated_pair_ids):
            ga = self.mj_model.pair_geom1[generated_pair_ids]
            gb = self.mj_model.pair_geom2[generated_pair_ids]
            pa, pb = self.mj_model.geom_priority[ga], self.mj_model.geom_priority[gb]
            da, db = self.mj_model.geom_condim[ga], self.mj_model.geom_condim[gb]
            self.mj_model.pair_dim[generated_pair_ids] = np.where(
                pa > pb, da, np.where(pb > pa, db, np.maximum(da, db))
            )
        self._generated_pair_ids = wp.array(generated_pair_ids, dtype=wp.int32, device=model.device)
        self._derived_pair_kernel = create_update_derived_pair_properties_kernel() if len(generated_pair_ids) else None
        if mjc_actuator_ctrl_source_list:
            # A force range has no effect on an actuator MuJoCo compiled without a force limit.
            actuator_effort_limited &= self.mj_model.actuator_forcelimited[None, :]
            self._mjc_actuator_effort_limited = wp.array(actuator_effort_limited, dtype=wp.int32, device=model.device)
        self._has_site_dependent_constants = bool(
            np.any(self.mj_model.wrap_type == mujoco.mjtWrap.mjWRAP_SITE)
            or np.any(
                np.isin(
                    self.mj_model.actuator_trntype,
                    (mujoco.mjtTrn.mjTRN_SITE, mujoco.mjtTrn.mjTRN_SLIDERCRANK),
                )
            )
        )
        self._wrap_geoms = np.unique(
            self.mj_model.wrap_objid[
                np.isin(self.mj_model.wrap_type, (mujoco.mjtWrap.mjWRAP_SPHERE, mujoco.mjtWrap.mjWRAP_CYLINDER))
            ]
        )
        self._canonical_bvh_aabb = self.mj_model.bvh_aabb.copy()
        self._canonical_body_ipos = self.mj_model.body_ipos.copy()
        self._canonical_body_iquat = self.mj_model.body_iquat.copy()
        self.mj_data = mujoco.MjData(self.mj_model)
        self._mj_const_data = None

        # Build MuJoCo qpos/qvel start index arrays for coordinate conversion kernels.
        # These map Newton template joint index → MuJoCo qpos/qvel start.
        # Loop joints get -1 (they have no MuJoCo qpos/qvel slots).
        # Must be created before _update_mjc_data which uses them.
        n_template_joints = len(selected_joints)
        mj_q_start_np = np.full(n_template_joints, -1, dtype=np.int32)
        mj_qd_start_np = np.full(n_template_joints, -1, dtype=np.int32)
        for j_template in range(n_template_joints):
            j_idx = selected_joints[j_template]
            mj_q_start_np[j_template] = joint_mjc_qpos_start[j_idx]
            mj_qd_start_np[j_template] = joint_mjc_dof_start[j_idx]
        # Validate that all non-loop joints got valid MuJoCo start indices
        for j_template in range(n_template_joints):
            j_idx = selected_joints[j_template]
            if joint_articulation[j_idx] >= 0 and j_idx not in kinematic_mocap_root_joints:
                assert mj_q_start_np[j_template] >= 0, (
                    f"Non-loop joint {j_idx} (template {j_template}) has no MuJoCo qpos mapping"
                )
                assert mj_qd_start_np[j_template] >= 0, (
                    f"Non-loop joint {j_idx} (template {j_template}) has no MuJoCo DOF mapping"
                )
        self.mj_q_start = wp.array(mj_q_start_np, dtype=wp.int32, device=model.device)
        self.mj_qd_start = wp.array(mj_qd_start_np, dtype=wp.int32, device=model.device)
        # Slide-joint coordinates of each particle body, or -1 for pinned particles and
        # particles without a body, whose state the solver leaves untouched.
        particle_body = np.array([-1 if body is None else body.id for body in particle_bodies], dtype=np.int32)
        # Index -1 selects the appended -1, which also covers models without joints.
        particle_jnt = np.append(self.mj_model.body_jntadr, -1)[particle_body]
        particle_qpos_adr = np.append(self.mj_model.jnt_qposadr, -1)[particle_jnt]
        particle_qvel_adr = np.append(self.mj_model.jnt_dofadr, -1)[particle_jnt]
        self._particle_qpos_adr = wp.array(particle_qpos_adr, dtype=wp.int32, device=model.device)
        self._particle_qvel_adr = wp.array(particle_qvel_adr, dtype=wp.int32, device=model.device)
        self._particle_pinned_body = wp.array(
            np.where(particle_jnt >= 0, -1, particle_body), dtype=wp.int32, device=model.device
        )
        self._particle_q0 = wp.array(model.particle_q.numpy()[selected_particles], dtype=wp.vec3, device=model.device)
        if self.enable_sleeping:
            qpos_treeid_np = np.full(self.mj_model.nq, -1, dtype=np.int32)
            for jointid in range(self.mj_model.njnt):
                qpos_start = int(self.mj_model.jnt_qposadr[jointid])
                qpos_end = (
                    int(self.mj_model.jnt_qposadr[jointid + 1])
                    if jointid + 1 < self.mj_model.njnt
                    else self.mj_model.nq
                )
                bodyid = int(self.mj_model.jnt_bodyid[jointid])
                qpos_treeid_np[qpos_start:qpos_end] = int(self.mj_model.body_treeid[bodyid])
            self._sleep_qpos_treeid = wp.array(qpos_treeid_np, dtype=wp.int32, device=model.device)

        self._update_mjc_data(self.mj_data, model, state)

        # now that the model is compiled, get the actual geom indices and compute
        # shape transform corrections
        shape_to_geom_idx = {}
        geom_to_shape_idx = {}
        for shape, geom_name in shape_mapping.items():
            geom_idx = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
            if geom_idx >= 0:
                shape_to_geom_idx[shape] = geom_idx
                geom_to_shape_idx[geom_idx] = shape

        site_to_shape_idx = {}
        for shape, site_name in site_mapping.items():
            site_idx = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_SITE, site_name)
            if site_idx >= 0:
                site_to_shape_idx[site_idx] = shape

        with wp.ScopedDevice(model.device):
            # create the MuJoCo Warp model
            sleep_policies = self.mj_model.tree_sleep_policy.copy()
            policy_never = self.mj_model.tree_sleep_policy == mujoco.mjtSleepPolicy.mjSLEEP_NEVER
            policy_allowed = self.mj_model.tree_sleep_policy == mujoco.mjtSleepPolicy.mjSLEEP_ALLOWED
            policy_init = self.mj_model.tree_sleep_policy == mujoco.mjtSleepPolicy.mjSLEEP_INIT
            self.mj_model.tree_sleep_policy[policy_never] = mujoco.mjtSleepPolicy.mjSLEEP_AUTO_NEVER
            self.mj_model.tree_sleep_policy[policy_allowed | policy_init] = mujoco.mjtSleepPolicy.mjSLEEP_AUTO_ALLOWED
            # Determine nworld for mapping dimensions
            nworld = model.world_count if separate_worlds else 1
            batch_sizes = dict.fromkeys(_MJW_BATCHED_MODEL_FIELDS, nworld) if nworld > 1 else None
            if batch_sizes is not None and len(generated_pair_ids):
                batch_sizes.update(geom_adhesion=nworld, pair_adhesion=nworld)
            try:
                self.mjw_model = mujoco_warp.put_model(self.mj_model, batch_sizes=batch_sizes)
                # Constants computed by notify_model_changed also reduce floats.
                # Enabling the option after construction is already too late.
                flags = mujoco_warp.DeterminismType
                self.mjw_model.opt.deterministic = (
                    flags.NONE if self._deterministic == wp.DeterministicMode.NOT_GUARANTEED else flags.ALL
                )
                if not self._use_mujoco_contacts:
                    # MuJoCo Warp bounds constraint rows by the geom pairs its own
                    # filter allows and sizes deterministic buffers from that bound.
                    # Newton contacts can join any two bodies.
                    self.mjw_model.max_efc_J_rownnz = max(
                        int(self.mjw_model.max_efc_J_rownnz), _max_contact_row_dofs(self.mj_model)
                    )
            finally:
                # MuJoCo Warp consumes only the compiled runtime policy. Keep
                # the authoring policy on the CPU model for inspection and MJCF export.
                self.mj_model.tree_sleep_policy[:] = sleep_policies

            self._update_derived_pair_properties(sync_cpu=True)
            # Newton contacts do not need a native initial contact set.
            restore_contact_disable = not disable_contacts and not self._use_mujoco_contacts
            if restore_contact_disable:
                self.mj_model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
            try:
                mujoco.mj_forward(self.mj_model, self.mj_data)
            finally:
                if restore_contact_disable:
                    self.mj_model.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_CONTACT)

            # --- Create unified mappings: MuJoCo[world, entity] -> Newton[entity] ---

            def entity_shape_mapping(index_to_shape, count):
                mapping = np.full((nworld, count), -1, dtype=np.int32)
                for index, shape in index_to_shape.items():
                    if shape_layout is None:
                        mapping[:, index] = shape
                    else:
                        mapping[:, index] = shape_world_mapping[shape]
                return mapping

            geom_shape_mapping = entity_shape_mapping(geom_to_shape_idx, self.mj_model.ngeom)
            self.mjc_geom_to_newton_shape = wp.array(geom_shape_mapping, dtype=wp.int32)
            self.mjc_site_to_newton_shape = wp.array(
                entity_shape_mapping(site_to_shape_idx, self.mj_model.nsite), dtype=wp.int32
            )
            if heterogeneous_geoms:
                self._initialize_geom_assets(
                    spec, mesh_assets, shape_mesh_names, hfield_assets, shape_hfield_names, geom_shape_mapping
                )

            # Scaled min_z per Newton shape (zero for non-heightfields): MuJoCo
            # heightfield elevations start at the geom origin, so syncing geom
            # poses from shape transforms must shift each heightfield by it.
            # Baked with the construction-time scale, like hfield_size, so the
            # two always agree and syncing needs no host read of shape_scale.
            shape_scale_np = model.shape_scale.numpy()
            shape_hfield_offset_np = np.zeros(model.shape_count, dtype=np.float32)
            for shape_idx in np.flatnonzero(shape_type == GeoType.HFIELD):
                hfield_src = model.shape_source[shape_idx]
                if hfield_src is not None:
                    shape_hfield_offset_np[shape_idx] = hfield_src.min_z * shape_scale_np[shape_idx][2]
            self._shape_hfield_offset = wp.array(shape_hfield_offset_np, dtype=wp.float32, device=model.device)

            converted_shapes = np.unique(geom_shape_mapping[geom_shape_mapping >= 0])
            # Newton contacts read shape_scale directly, so only native contacts pin per-world mesh scales.
            compiled_types = (
                (GeoType.MESH, GeoType.CONVEX_MESH, GeoType.CONE)
                if heterogeneous_geoms and self._use_mujoco_contacts and not disable_contacts
                else (GeoType.CONE,)
            )
            if model._has_variant_rows:
                # Variant rows take the scale of their variant shape; with Newton contacts their geoms are unused.
                converted_shapes = converted_shapes[~model._shape_variant_row.numpy()[converted_shapes]]
            self._compiled_mesh_shape_indices = converted_shapes[np.isin(shape_type[converted_shapes], compiled_types)]
            self._compiled_mesh_shape_scales = shape_scale_np[self._compiled_mesh_shape_indices].copy()

            # Create mjc_body_to_newton: MuJoCo[world, body] -> Newton body
            # body_mapping is {newton_body_id: mjc_body_id}, we need to invert it
            # and expand to 2D for all worlds
            nbody = self.mj_model.nbody
            bodies_per_world = model.body_count // model.world_count
            body_to_newton_template = np.full(nbody, -1, dtype=np.int32)
            for newton_body, mjc_body in body_mapping.items():
                if newton_body >= 0:  # Skip world body (-1 -> 0)
                    body_to_newton_template[mjc_body] = newton_body % bodies_per_world
            mjc_body_to_newton_np = self._tile_world_mapping(body_to_newton_template, nworld, bodies_per_world)
            self.mjc_body_to_newton = wp.array(mjc_body_to_newton_np, dtype=wp.int32)

            # Common variables for mapping creation
            njnt = self.mj_model.njnt
            joints_per_world = model.joint_count // model.world_count
            dofs_per_world = model.joint_dof_count // model.world_count

            # Every body attached by a fixed joint can have per-world joint frames.
            # Mocap roots are already updated from their joint state.
            if jointless_bodies:
                body_ids = [body_mapping[body] for body in jointless_bodies]
                template_joints = np.asarray(list(jointless_bodies.values()), dtype=np.int32)
                if separate_worlds:
                    template_joints %= joints_per_world
                joint_ids = self._tile_world_mapping(template_joints, nworld, joints_per_world)
                self._jointless_body_ids = wp.array(body_ids, dtype=wp.int32, device=model.device)
                self._jointless_body_joints = wp.array(joint_ids, dtype=wp.int32, device=model.device)

            # Map each Newton DOF to the child body of its parent joint.
            # This is used to apply kinematic body flags to MuJoCo dof_armature.
            # np.repeat derives the DOF layout from joint_dof_dim alone, so it relies on each joint's
            # DOFs being contiguous and ordered by joint index.
            dof_counts = joint_dof_dim[:, 0] + joint_dof_dim[:, 1]
            newton_dof_to_body_np = np.repeat(joint_child, dof_counts)
            self.newton_dof_to_body = wp.array(newton_dof_to_body_np, dtype=wp.int32)

            # Map each Newton body to the qd_start of its free/DISTANCE joint (or -1).
            # Use selected_joints as the template and tile offsets across worlds.
            template_joint_types = joint_type[selected_joints]
            free_mask = np.isin(template_joint_types, (JointType.FREE, JointType.DISTANCE))
            body_free_qd_start_np = np.full(model.body_count, -1, dtype=np.int32)
            if np.any(free_mask):
                template_children = joint_child[selected_joints] % bodies_per_world
                template_qd_start = joint_qd_start[selected_joints] % dofs_per_world
                child_free = template_children[free_mask]
                qd_start_free = template_qd_start[free_mask]
                world_body_offsets = (np.arange(model.world_count, dtype=np.int32) * bodies_per_world)[:, None]
                world_qd_offsets = (np.arange(model.world_count, dtype=np.int32) * dofs_per_world)[:, None]
                body_indices = (child_free[None, :] + world_body_offsets).ravel()
                qd_starts = (qd_start_free[None, :] + world_qd_offsets).ravel()
                body_free_qd_start_np[body_indices] = qd_starts

            self.body_free_qd_start = wp.array(body_free_qd_start_np, dtype=wp.int32)

            # Create mjc_mocap_to_newton_jnt: MuJoCo[world, mocap] -> Newton joint index.
            # These mocap bodies are Newton roots attached to world by a
            # FIXED or fully-locked D6 joint, or massless kinematic roots.
            # Static world shapes are not represented here.
            nmocap = self.mj_model.nmocap
            # Template joint -> mocap body posed from that joint's state each step.
            jnt_mocap = np.full(n_template_joints, -1, dtype=np.int32)
            if nmocap > 0:
                mocap_to_newton_jnt_template = np.full(nmocap, -1, dtype=np.int32)
                body_mocapid = self.mj_model.body_mocapid
                # Keep the earliest Newton joint when multiple joints share a child.
                child_to_first_joint: dict[int, int] = {}
                for j in range(joints_per_world):
                    child_to_first_joint.setdefault(int(joint_child[j]), j)
                for mjc_body in range(nbody):
                    mocap_idx = body_mocapid[mjc_body]
                    if mocap_idx < 0:
                        continue
                    newton_body = mjc_body_to_newton_np[0, mjc_body]
                    if newton_body < 0:
                        continue
                    newton_body_template = newton_body % bodies_per_world
                    mocap_to_newton_jnt_template[mocap_idx] = child_to_first_joint.get(newton_body_template, -1)
                mapped = mocap_to_newton_jnt_template >= 0
                jnt_mocap[mocap_to_newton_jnt_template[mapped]] = np.flatnonzero(mapped)
                mjc_mocap_to_newton_jnt_np = self._tile_world_mapping(
                    mocap_to_newton_jnt_template, nworld, joints_per_world
                )
                self.mjc_mocap_to_newton_jnt = wp.array(mjc_mocap_to_newton_jnt_np, dtype=wp.int32)
            else:
                self.mjc_mocap_to_newton_jnt = None

            # Bodies that cannot be kinematic: all but fixed roots, mocap roots, and welded roots.
            self._root_bodies = np.zeros(model.body_count, dtype=bool)
            self._root_bodies[joint_child[joint_parent == -1]] = True
            fixed_roots = (joint_parent == -1) & (joint_dof_dim[:, 0] + joint_dof_dim[:, 1] == 0)
            self._kinematic_unsupported_bodies = np.ones(model.body_count, dtype=bool)
            self._kinematic_unsupported_bodies[joint_child[fixed_roots]] = False
            self._kinematic_mocap_root_bodies = np.zeros(model.body_count, dtype=bool)
            if kinematic_mocap_root_joints:
                template_root = joint_child[kinematic_mocap_root_joints] % bodies_per_world
                roots = (np.arange(nworld)[:, None] * bodies_per_world + template_root[None, :]).ravel()
                self._kinematic_mocap_root_bodies[roots] = True
                self._kinematic_unsupported_bodies[roots] = False
            if kinematic_weld_roots:
                template_jnt = np.array([t[0] for t in kinematic_weld_roots], dtype=np.int32) % joints_per_world
                weld_jnt = self._tile_world_mapping(template_jnt, nworld, joints_per_world)
                self._kinematic_weld_jnt = wp.array(weld_jnt, dtype=wp.int32)
                self._kinematic_weld_body = joint_child[weld_jnt]
                self._kinematic_unsupported_bodies[self._kinematic_weld_body.ravel()] = False
                weld_eq = np.array([eq.id for eq in kinematic_welds], dtype=np.int32)
                self._kinematic_weld_eq = wp.array(weld_eq, dtype=wp.int32)
                self._kinematic_weld_eq_np = weld_eq
            if np.any(jnt_mocap >= 0):
                self._jnt_mocap = wp.array(jnt_mocap, dtype=wp.int32)

            # Create mjc_jnt_to_newton_jnt: MuJoCo[world, joint] -> Newton joint index
            # selected_joints[idx] is the Newton template joint index
            jnt_to_newton_jnt_template = np.full(njnt, -1, dtype=np.int32)
            if dofs_per_world:
                dof_to_newton_joint = np.full(dofs_per_world, -1, dtype=np.int32)
                # Fill in reverse order so the first selected joint wins each DOF.
                for j in reversed(selected_joints):
                    start = joint_qd_start[j] % dofs_per_world
                    linear, angular = joint_dof_dim[j]
                    dof_to_newton_joint[start : start + linear + angular] = j
                for template_dof, mjc_jnt in enumerate(dof_to_mjc_joint):
                    if mjc_jnt >= 0:
                        j = dof_to_newton_joint[template_dof]
                        if j >= 0:
                            jnt_to_newton_jnt_template[mjc_jnt] = j
            mjc_jnt_to_newton_jnt_np = self._tile_world_mapping(jnt_to_newton_jnt_template, nworld, joints_per_world)
            self.mjc_jnt_to_newton_jnt = wp.array(mjc_jnt_to_newton_jnt_np, dtype=wp.int32)

            # Create mjc_jnt_to_newton_dof: MuJoCo[world, joint] -> Newton DOF start
            # joint_mjc_dof_start[template_joint] -> mjc_dof_start
            # dof_to_mjc_joint[template_dof] -> mjc_joint
            jnt_to_newton_dof_template = np.full(njnt, -1, dtype=np.int32)
            for template_dof, mjc_jnt in enumerate(dof_to_mjc_joint):
                if mjc_jnt >= 0 and jnt_to_newton_dof_template[mjc_jnt] < 0:
                    jnt_to_newton_dof_template[mjc_jnt] = template_dof
            mjc_jnt_to_newton_dof_np = self._tile_world_mapping(jnt_to_newton_dof_template, nworld, dofs_per_world)
            self.mjc_jnt_to_newton_dof = wp.array(mjc_jnt_to_newton_dof_np, dtype=wp.int32)

            # Create mjc_dof_to_newton_dof: MuJoCo[world, dof] -> Newton DOF
            nv = self.mj_model.nv  # Number of DOFs in MuJoCo
            dof_to_newton_dof_template = np.full(nv, -1, dtype=np.int32)
            # joint_mjc_dof_start tells us where each Newton template joint's DOFs start in MuJoCo
            for j, mjc_dof_start in enumerate(joint_mjc_dof_start):
                if mjc_dof_start >= 0:
                    newton_dof_start = joint_qd_start[j]
                    lin_count, ang_count = joint_dof_dim[j]
                    total_dofs = lin_count + ang_count
                    for d in range(total_dofs):
                        mjc_dof = mjc_dof_start + d
                        template_newton_dof = (newton_dof_start % dofs_per_world) + d
                        dof_to_newton_dof_template[mjc_dof] = template_newton_dof
            mjc_dof_to_newton_dof_np = self._tile_world_mapping(dof_to_newton_dof_template, nworld, dofs_per_world)
            self.mjc_dof_to_newton_dof = wp.array(mjc_dof_to_newton_dof_np, dtype=wp.int32)

            # Create mjc_eq_to_newton_eq: MuJoCo[world, eq] -> Newton equality constraint
            # selected_constraints[idx] is the Newton template constraint index
            neq = self.mj_model.neq
            eq_constraints_per_world = _equality_constraint_count(model) // model.world_count
            world_offsets = np.arange(nworld, dtype=np.int32)
            mjc_eq_to_newton_eq_np = np.full((nworld, neq), -1, dtype=np.int32)
            mjc_eq_to_newton_jnt_np = np.full((nworld, neq), -1, dtype=np.int32)
            for mjc_eq, newton_eq in mjc_eq_to_newton_eq_dict.items():
                template_eq = newton_eq % eq_constraints_per_world if eq_constraints_per_world > 0 else newton_eq
                mjc_eq_to_newton_eq_np[:, mjc_eq] = world_offsets * eq_constraints_per_world + template_eq
            for mjc_eq, newton_jnt in mjc_eq_to_newton_jnt.items():
                template_jnt = newton_jnt % joints_per_world if joints_per_world > 0 else newton_jnt
                mjc_eq_to_newton_jnt_np[:, mjc_eq] = world_offsets * joints_per_world + template_jnt
            self.mjc_eq_to_newton_eq = wp.array(mjc_eq_to_newton_eq_np, dtype=wp.int32)
            self.mjc_eq_to_newton_jnt = wp.array(mjc_eq_to_newton_jnt_np, dtype=wp.int32)

            jnt_connect_hinge_side_np = np.zeros((nworld, neq), dtype=np.int32)
            for mjc_eq_id, side in jnt_connect_hinge_side.items():
                jnt_connect_hinge_side_np[:, mjc_eq_id] = side
            self.jnt_connect_hinge_side = wp.array(jnt_connect_hinge_side_np, dtype=wp.int32)

            # Ensure no eq is claimed by both the regular and joint-connect paths.
            assert not np.any((mjc_eq_to_newton_eq_np >= 0) & (mjc_eq_to_newton_jnt_np >= 0)), (
                "mjc_eq_to_newton_eq and mjc_eq_to_newton_jnt overlap -- both kernels would write to the same eq_data slot"
            )

            mjc_eq_to_newton_joint_mimic_np = np.full((nworld, neq), -1, dtype=np.int32)
            for mjc_eq, newton_joint in mjc_eq_to_newton_joint_mimic_dict.items():
                template_joint = newton_joint % joints_per_world if joints_per_world > 0 else newton_joint
                for w in range(nworld):
                    mjc_eq_to_newton_joint_mimic_np[w, mjc_eq] = w * joints_per_world + template_joint
            self.mjc_eq_to_newton_joint_mimic = wp.array(
                mjc_eq_to_newton_joint_mimic_np,
                dtype=wp.int32,
            )

            # Create mjc_tendon_to_newton_tendon: MuJoCo[world, tendon] -> Newton tendon
            # selected_tendons[idx] is the Newton template tendon index
            ntendon = self.mj_model.ntendon
            if ntendon > 0:
                # Get tendon count per world from custom attributes
                mujoco_attrs = getattr(model, "mujoco", None)
                tendon_world = getattr(mujoco_attrs, "tendon_world", None) if mujoco_attrs else None
                if tendon_world is not None:
                    total_tendons = len(tendon_world)
                    tendons_per_world = total_tendons // model.world_count if model.world_count > 0 else total_tendons
                else:
                    tendons_per_world = ntendon
                mjc_tendon_to_newton_tendon_np = np.full((nworld, ntendon), -1, dtype=np.int32)
                for mjc_tendon, newton_tendon in enumerate(selected_tendons):
                    template_tendon = newton_tendon % tendons_per_world if tendons_per_world > 0 else newton_tendon
                    mjc_tendon_to_newton_tendon_np[:, mjc_tendon] = world_offsets * tendons_per_world + template_tendon
                self.mjc_tendon_to_newton_tendon = wp.array(mjc_tendon_to_newton_tendon_np, dtype=wp.int32)

            # Create mjc_pair_to_newton_pair: MuJoCo[world, pair] -> Newton pair row
            # mjc_pair_entries holds (mjc_pair, newton_row) entries; MuJoCo sorts
            # pairs and reassigns their IDs during compilation, so the pair ID is
            # read after compilation. A count cannot express which row produced a
            # pair: a shared block of rows, per-world blocks and global rows all
            # give a different answer from the same row and world counts.
            npair = self.mj_model.npair
            if npair > 0:
                mjc_pair_to_newton_pair_np = np.full((nworld, npair), -1, dtype=np.int32)
                mujoco_attrs = getattr(model, "mujoco", None)
                pair_world = getattr(mujoco_attrs, "pair_world", None) if mujoco_attrs is not None else None
                if pair_world is not None:
                    pair_world_np = pair_world.numpy()
                    # Rows of each world in authored order, shape [nworld, rows per world].
                    world_rows = np.flatnonzero(pair_world_np >= 0)
                    world_rows = world_rows[np.argsort(pair_world_np[world_rows], kind="stable")]
                    world_rows = world_rows.reshape(nworld, len(world_rows) // nworld)
                    pair_row_rank = np.full(len(pair_world_np), -1, dtype=np.int32)
                    pair_row_rank[world_rows] = np.arange(world_rows.shape[1], dtype=np.int32)
                    for mjc_pair, newton_pair in mjc_pair_entries:
                        # Read the compiled ID after MuJoCo sorts/reassigns pair IDs.
                        mjc_pair_index = mjc_pair.id
                        owner = int(pair_world_np[newton_pair])
                        if owner < 0:
                            # Global rows belong to no world, so every world
                            # reads them at the absolute index they were authored at.
                            mjc_pair_to_newton_pair_np[:, mjc_pair_index] = newton_pair
                        else:
                            mjc_pair_to_newton_pair_np[:, mjc_pair_index] = world_rows[:, pair_row_rank[newton_pair]]
                self.mjc_pair_to_newton_pair = wp.array(mjc_pair_to_newton_pair_np, dtype=wp.int32)

            if separate_worlds:
                nworld = model.world_count
            else:
                nworld = 1

            njmax_requested = njmax

            def constraint_rows_per_contact() -> int:
                max_contact_dim = max(
                    1,
                    int(np.max(self.mj_model.geom_condim, initial=1)),
                    int(np.max(self.mj_model.pair_dim, initial=1)),
                    int(np.max(self.mj_model.flex_condim, initial=1)),
                )
                if self.mj_model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC:
                    return max_contact_dim
                return max(1, 2 * (max_contact_dim - 1))

            # TODO find better heuristics to determine nconmax and njmax
            if disable_contacts:
                nconmax = 0
            elif not self._use_mujoco_contacts:
                if nconmax is None:
                    # The initialization forward intentionally produces no contacts
                    # in this mode, so size MJWarp from Newton's collision budget.
                    newton_contact_max = model.rigid_contact_max or _estimate_rigid_contact_max(model)
                    nconmax = (newton_contact_max + nworld - 1) // nworld

                if njmax is None:
                    from mujoco_warp._src.io import _default_njmax as estimate_mujoco_warp_njmax

                    # MJWarp stores contacts in one heterogeneous buffer, so every
                    # contact can belong to any compatible world even though
                    # nconmax is passed as a per-world allocation. Constraint rows
                    # are strictly per-world, so size them from the busiest-world
                    # topology rather than duplicating the global capacity.
                    per_world_contact_max = _estimate_rigid_contact_max_per_world(model, nconmax * nworld)
                    njmax = max(
                        estimate_mujoco_warp_njmax(self.mj_model, self.mj_data),
                        self.mj_data.nefc + per_world_contact_max * constraint_rows_per_contact(),
                    )
            else:
                if nconmax is not None and nconmax < self.mj_data.ncon:
                    warnings.warn(
                        f"[WARNING] Value for nconmax is changed from {nconmax} to {self.mj_data.ncon} following an MjWarp requirement.",
                        NewtonWarning,
                        stacklevel=2,
                    )
                    nconmax = self.mj_data.ncon

                if njmax is None:
                    from mujoco_warp._src.io import _default_nconmax, _default_njmax

                    # MuJoCo Warp's default njmax does not follow nconmax, so size the
                    # rows from the per-world contact capacity as the Newton-contacts
                    # branch does; otherwise raising nconmax alone overflows the rows.
                    # The initial nefc already holds the rows of contacts active at init,
                    # so only the non-contact rows are added to the contact capacity;
                    # _default_njmax still covers the initial nefc.
                    contact_max = nconmax if nconmax is not None else _default_nconmax(self.mj_model, self.mj_data)
                    non_contact_rows = self.mj_data.ne + self.mj_data.nf + self.mj_data.nl
                    njmax = max(
                        _default_njmax(self.mj_model, self.mj_data),
                        non_contact_rows + contact_max * constraint_rows_per_contact(),
                    )

            if njmax is not None and njmax < self.mj_data.nefc:
                warnings.warn(
                    f"[WARNING] Value for njmax is changed from {njmax} to {self.mj_data.nefc} following an MjWarp requirement.",
                    NewtonWarning,
                    stacklevel=2,
                )
                njmax = self.mj_data.nefc

            # Each weld adds 6 rows while active. Reserve rows for roots kinematic in some world but
            # not in the template; roots made kinematic later share njmax's headroom with contacts.
            from mujoco_warp._src.io import _default_njmax

            active_welds = sum(t[2] for t in kinematic_weld_roots)
            reserved_weld_rows = 6 * sum(t[3] and not t[2] for t in kinematic_weld_roots)
            if reserved_weld_rows and njmax_requested is None:
                njmax = (njmax or _default_njmax(self.mj_model, self.mj_data)) + reserved_weld_rows
            elif reserved_weld_rows and njmax < self.mj_data.nefc + reserved_weld_rows:
                warnings.warn(
                    f"njmax={njmax} leaves no room for the {reserved_weld_rows} weld rows that kinematic roots "
                    "need once they turn kinematic in every world; constraints may overflow.",
                    NewtonWarning,
                    stacklevel=_external_warning_stacklevel(),
                )
            # Native MuJoCo grows its constraint storage on demand.
            if kinematic_weld_roots and not self.use_mujoco_cpu:
                headroom = (njmax or _default_njmax(self.mj_model, self.mj_data)) - self.mj_data.nefc
                self._kinematic_weld_capacity = active_welds + max(0, headroom) // 6

            if njmax_nnz is not None and self.mjw_model.is_sparse:
                initial_required_nnz = self._get_initial_jacobian_nnz()
                minimum_njmax_nnz = max(1, initial_required_nnz)
                if njmax_nnz < minimum_njmax_nnz:
                    raise ValueError(
                        f"njmax_nnz={njmax_nnz} is too small: sparse Jacobian storage requires capacity "
                        f"of at least {minimum_njmax_nnz}; the initial Jacobian contains "
                        f"{initial_required_nnz} nonzeros."
                    )
            elif njmax_nnz is None and self.mjw_model.is_sparse:
                from mujoco_warp._src.io import (
                    _calculate_max_contact_nnz,
                    _default_nconmax,
                    _default_njmax,
                    _default_njmax_nnz,
                )

                default_njmax = njmax if njmax is not None else _default_njmax(self.mj_model, self.mj_data)
                # MJWarp only counts friction that is nonzero at construction, but
                # notify_model_changed() can enable it on any DOF or tendon later.
                njmax_nnz = (
                    _default_njmax_nnz(
                        self.mj_model,
                        nconmax if nconmax is not None else _default_nconmax(self.mj_model, self.mj_data),
                        default_njmax,
                    )
                    + self.mj_model.nv
                    + int(self.mj_model.ten_J_rownnz.sum())
                )
                if not self._use_mujoco_contacts:
                    # MJWarp sizes contact rows for the geom pairs its own filter
                    # allows; Newton contacts can join any two bodies.
                    wider_rows = _max_contact_row_dofs(self.mj_model) - _calculate_max_contact_nnz(self.mj_model)
                    njmax_nnz += default_njmax * max(0, wider_rows)

            # MuJoCo's bindings expose unallocated efm_* arrays as uninitialized memory,
            # whose float32 conversion can spuriously warn about overflow.
            with np.errstate(over="ignore"):
                self.mjw_data = mujoco_warp.put_data(
                    self.mj_model,
                    self.mj_data,
                    nworld=nworld,
                    nconmax=nconmax,
                    njmax=njmax,
                    njmax_nnz=njmax_nnz,
                )
            self._held_target_q = self._held_target_qd = None
            if self.mjc_actuator_to_target_q_axis_idx is not None and np.any(
                self.mjc_actuator_to_target_q_axis_idx.numpy() == TARGET_AXIS_SCALAR_PD
            ):
                self._held_target_q = wp.zeros_like(self.mjw_data.ctrl)
                self._held_target_qd = wp.zeros_like(self.mjw_data.ctrl)
            if self.enable_sleeping:
                self._capture_initial_sleeping_state()
                self._sleep_qpos = wp.empty_like(self.mjw_data.qpos)
                self._sleep_tree_changed = wp.zeros(
                    (nworld, self.mjw_model.ntree),
                    dtype=wp.int32,
                    device=self.model.device,
                )
                if self._jnt_mocap is not None:
                    self._mocap_root_moved = wp.zeros(nworld, dtype=wp.bool, device=self.model.device)

            if not self.use_mujoco_cpu:
                self._set_mujoco_warp_module_options()

            # expand per-world solver option fields (model fields are batched by put_model)
            self._expand_option_fields(self.mjw_model, nworld)

            self._allocate_notify_model_changed_scratch()

            # update solver options from Newton model (only if not overridden by constructor)
            self._update_solver_options(overridden_options=overridden_options)

            if self.mj_model.neq and not self.use_mujoco_cpu:
                self._mark_inferred_weld_poses()

            # so far we have only defined the first world,
            # now complete the data from the Newton model
            self.notify_model_changed(ModelFlags.ALL)
            if self.mj_model.neq:
                # Freeze weld poses MuJoCo inferred per world; set_const would re-infer welds marked in eq_data[11].
                eq_data = self.mjw_model.eq_data.numpy()
                eq_data[..., 11] = 0.0
                self.mjw_model.eq_data.assign(eq_data)
                self.mj_model.eq_data[:, 11] = 0.0
            self._resolve_joint_springdamper(spec)
            self._resolve_joint_target_damping(spec, joint_target_position_rows)
            if not self.use_mujoco_cpu:
                # Keep the host template coherent after construction. Runtime
                # GPU notifications intentionally update only device arrays.
                self.mj_model.jnt_solref[:] = self.mjw_model.jnt_solref.numpy()[0]
                # Replace the temporary compilation ranges for equal limits and
                # zero effort limits with the restored values.
                self.mj_model.jnt_range[:] = self.mjw_model.jnt_range.numpy()[0]
                self.mj_model.jnt_actfrcrange[:] = self.mjw_model.jnt_actfrcrange.numpy()[0]

            if target_filename:
                if generated_pair_entries:
                    for pair in generated_pair_entries:
                        pair.condim = int(self.mj_model.pair_dim[pair.id])
                    for field in ("solref", "solreffriction", "solimp", "friction", "margin", "gap", "adhesion"):
                        values = getattr(self.mjw_model, f"pair_{field}").numpy()[0]
                        for pair in generated_pair_entries:
                            setattr(pair, field, values[pair.id])
                # Only persist ``solreflimit`` for ``SOLREF_MODE_RAW`` joints
                # (authored MuJoCo values). For ``SOLREF_MODE_FORCE_SPACE``
                # the runtime ``jnt_solref`` is the post-``factor`` value;
                # writing it back would, on re-import, look like an
                # authored ``solreflimit`` (RAW mode) and silently freeze
                # the Newton force-space ``joint_limit_ke``/``kd`` semantics
                # — subsequent edits to those Newton gains would no longer
                # change the constraint behaviour. For ``MJCF_DEFAULT``
                # joints we similarly skip so MuJoCo's implicit default
                # ``(0.02, 1.0)`` round-trips as the "no attribute"
                # serialisation that the importer reads back as
                # ``MJCF_DEFAULT``.
                #
                # Note: ``save_to_mjcf`` is *not* a fully semantic
                # round-trip for ``FORCE_SPACE`` joints — MJCF cannot
                # express "use Newton force-space scaling with these
                # gains", only the resulting solref. Users who need to
                # reload force-space joint dynamics must reapply
                # ``joint_limit_ke``/``kd`` (and the FORCE_SPACE mode) on
                # the rebuilt model.
                jnt_to_newton_dof = self.mjc_jnt_to_newton_dof.numpy()[0]
                joint_actuators = np.isin(
                    self.mj_model.actuator_trntype,
                    (mujoco.mjtTrn.mjTRN_JOINT, mujoco.mjtTrn.mjTRN_JOINTINPARENT),
                )
                actuated_joints = set(self.mj_model.actuator_trnid[joint_actuators, 0])
                # The joint clamp also limits tendon, site, and body actuators.
                # Their reach depends on the configuration, so treat every
                # joint as actuated when any of them exist.
                any_joint_actuated = not joint_actuators.all()
                # With any actuator present, MuJoCo routes actuator-side gravity
                # compensation through the joint clamp as well.
                gravcomp_actuated = self.mj_model.nu > 0 and self.mj_model.ngravcomp > 0
                # ``joint_solref_limit_mode`` is the per-DOF
                # ``mujoco.solreflimit_mode`` array fetched at the start of
                # ``_convert_to_mjc`` (see the ``get_custom_attribute`` block).
                # It is ``None`` only when the custom attribute is not
                # registered, in which case every joint defaults to the
                # FORCE_SPACE branch below.
                for mjc_jnt, solref in enumerate(self.mj_model.jnt_solref):
                    newton_dof = int(jnt_to_newton_dof[mjc_jnt])
                    if newton_dof < 0:
                        continue
                    if (
                        int(self.mj_model.jnt_type[mjc_jnt])
                        in (mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE)
                        and joint_effort_limit[newton_dof] == 0.0
                    ):
                        if (
                            any_joint_actuated
                            or mjc_jnt in actuated_joints
                            or (gravcomp_actuated and self.mj_model.jnt_actgravcomp[mjc_jnt])
                        ):
                            j = int(np.searchsorted(joint_qd_start, newton_dof, side="right") - 1)
                            axis = int(newton_dof - joint_qd_start[j])
                            raise ValueError(
                                f"Joint '{model.joint_label[j]}' axis {axis} has joint_effort_limit=0, "
                                "which MJCF cannot represent for a joint that receives actuator forces. "
                                "Omit save_to_mjcf to simulate this joint with zero actuator force."
                            )
                        # Without actuator forces the clamp has no effect. Do not
                        # persist the temporary nonzero compilation range.
                        spec.joints[mjc_jnt].actfrclimited = False
                        spec.joints[mjc_jnt].actfrcrange = (0.0, 0.0)
                    if not self.mj_model.jnt_limited[mjc_jnt]:
                        continue
                    mode = (
                        int(joint_solref_limit_mode[newton_dof])
                        if joint_solref_limit_mode is not None
                        else SOLREF_MODE_FORCE_SPACE
                    )
                    if mode == SOLREF_MODE_RAW:
                        spec.joints[mjc_jnt].solref_limit = solref
                # Inactive welds would import as fixed joints. Active ones become ordinary
                # welds holding their root at its qpos0 pose, as the runtime lock is not exported.
                qpos0_data = mujoco.MjData(self.mj_model)
                mujoco.mj_kinematics(self.mj_model, qpos0_data)
                for eq in kinematic_welds:
                    if not eq.active:
                        spec.delete(eq)
                        continue
                    body = self.mj_model.body(eq.name1).id
                    # relpose is the world's pose in the root frame.
                    world_pos = -qpos0_data.xmat[body].reshape(3, 3).T @ qpos0_data.xpos[body]
                    world_quat = qpos0_data.xquat[body] * (1.0, -1.0, -1.0, -1.0)
                    eq.data[0:11] = [0.0, 0.0, 0.0, *world_pos, *world_quat, 1.0]
                    eq.solref = spec.default.equality.solref
                # MuJoCo 4.0 writes an infinite force range as "0 0", which does not load while limited.
                for joint in spec.joints:
                    if np.isinf(joint.actfrcrange).any():
                        joint.actfrclimited = mujoco.mjtLimited.mjLIMITED_FALSE
                with open(target_filename, "w") as f:
                    f.write(spec.to_xml())
                    logger.info("Saved mujoco model to %s", os.path.abspath(target_filename))

    def _get_initial_jacobian_nnz(self) -> int:
        """Return the nonzero count of the initial MuJoCo constraint Jacobian."""
        mujoco, _ = self.import_mujoco()
        if mujoco.mj_isSparse(self.mj_model):
            return int(np.sum(self.mj_data.efc_J_rownnz[: self.mj_data.nefc], dtype=np.int64))

        initial_jacobian = self.mj_data.efc_J.reshape((-1, self.mj_model.nv))[: self.mj_data.nefc]
        return int(np.count_nonzero(initial_jacobian))

    def _initialize_geom_assets(self, spec, assets, shape_mesh_names, hfield_assets, shape_hfield_names, geom_shapes):
        """Install complete mesh collision data, and each world's mesh and heightfield assets with compiled bounds."""
        if not shape_mesh_names and not shape_hfield_names:
            return
        mujoco = self._mujoco
        dataid = np.tile(self.mj_model.geom_dataid, (geom_shapes.shape[0], 1))
        size = np.tile(self.mj_model.geom_size, (geom_shapes.shape[0], 1, 1))
        aabb = np.tile(self.mj_model.geom_aabb.reshape(-1, 2, 3), (geom_shapes.shape[0], 1, 1, 1))
        rbound = np.tile(self.mj_model.geom_rbound, (geom_shapes.shape[0], 1))
        if shape_mesh_names:
            self._map_mesh_assets(spec, assets, shape_mesh_names, geom_shapes, dataid, size, aabb, rbound)
        if shape_hfield_names:
            # MuJoCo compiles every heightfield asset, but bounds only for geoms that use
            # one, so compile a geom per heightfield to read the bounds of each world's.
            catalog = mujoco.MjSpec()
            for name, params in hfield_assets.items():
                catalog.add_hfield(name=name, **params)
                catalog.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=name)
            source = catalog.compile()
            catalog_geom = {name: geom for geom, name in enumerate(hfield_assets)}
            # The final entry maps absent shapes (-1) to no heightfield.
            shape_hfield_ids = np.full(self.model.shape_count + 1, -1, dtype=np.int32)
            shape_catalog_geoms = np.full(self.model.shape_count + 1, -1, dtype=np.int32)
            for shape, name in shape_hfield_names.items():
                shape_hfield_ids[shape] = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_HFIELD, name)
                shape_catalog_geoms[shape] = catalog_geom[name]
            hfield_mask = shape_hfield_ids[geom_shapes] >= 0
            source_geom = shape_catalog_geoms[geom_shapes][hfield_mask]
            dataid[hfield_mask] = shape_hfield_ids[geom_shapes][hfield_mask]
            size[hfield_mask] = source.geom_size[source_geom]
            aabb[hfield_mask] = source.geom_aabb[source_geom].reshape(-1, 2, 3)
            rbound[hfield_mask] = source.geom_rbound[source_geom]

        missing = geom_shapes < 0
        dataid[missing] = -1
        size[missing] = 0.0
        aabb[missing] = 0.0
        rbound[missing] = 0.0
        if np.all(dataid == dataid[:1]):
            dataid = dataid[:1]
        self.mjw_model.geom_dataid = wp.array(dataid, dtype=wp.int32, device=self.model.device)
        self.mjw_model.geom_size = wp.array(size, dtype=wp.vec3, device=self.model.device)
        self.mjw_model.geom_aabb = wp.array(aabb, dtype=wp.vec3, device=self.model.device)
        self.mjw_model.geom_rbound = wp.array(rbound, dtype=float, device=self.model.device)

    def _map_mesh_assets(self, spec, assets, shape_mesh_names, geom_shapes, dataid, size, aabb, rbound):
        """Install complete mesh collision data and write each world's mesh assets and compiled bounds in place."""
        mujoco = self._mujoco
        source = self.mj_model
        source_geoms = {
            int(mesh): geom
            for geom, mesh in enumerate(source.geom_dataid)
            if source.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
        }
        if len(source_geoms) != source.nmesh:
            # MuJoCo omits hull graphs and polygons for unreferenced assets.
            catalog = mujoco.MjSpec()
            for mesh in spec.meshes:
                catalog.add_mesh(**assets[mesh.name])
                catalog.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name)
            source = catalog.compile()
            source_geoms = {int(mesh): geom for geom, mesh in enumerate(source.geom_dataid)}
            # put_model also derives mesh fields that MjModel lacks.
            catalog_model = self._mujoco_warp.put_model(source)
            for field in fields(self.mjw_model):
                if field.name.startswith(("mesh_", "nmesh")) or field.name == "npolygonmax":
                    setattr(self.mjw_model, field.name, getattr(catalog_model, field.name))

        mesh_ids = {name: mujoco.mj_name2id(source, mujoco.mjtObj.mjOBJ_MESH, name) for name in assets}
        # Both compiles retain registration order, including meshes used by cones.
        for name, mesh_id in mesh_ids.items():
            if mesh_id != mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_MESH, name):
                raise RuntimeError("MuJoCo mesh asset ordering changed during catalog compilation.")
        # The final entry maps absent shapes (-1) to no mesh.
        shape_mesh_ids = np.full(self.model.shape_count + 1, -1, dtype=np.int32)
        for shape, name in shape_mesh_names.items():
            shape_mesh_ids[shape] = mesh_ids[name]
        mapped_mesh_ids = shape_mesh_ids[geom_shapes]
        mesh_mask = mapped_mesh_ids >= 0
        mesh_geoms = np.asarray([source_geoms[mesh] for mesh in range(source.nmesh)])
        source_geom = mesh_geoms[mapped_mesh_ids[mesh_mask]]
        dataid[mesh_mask] = mapped_mesh_ids[mesh_mask]
        size[mesh_mask] = source.geom_size[source_geom]
        aabb[mesh_mask] = source.geom_aabb[source_geom].reshape(-1, 2, 3)
        rbound[mesh_mask] = source.geom_rbound[source_geom]

    def _expand_option_fields(self, mj_model: MjWarpModel, nworld: int):
        """Tile per-world solver option and statistic arrays to ``nworld`` entries.

        Top-level model fields are batched by ``mujoco_warp.put_model`` via
        ``batch_sizes``; nested ``opt`` and ``stat`` arrays are not covered by
        that API and are expanded here.
        """
        if nworld == 1:
            return

        # Solver option fields to expand (nested in mj_model.opt)
        opt_fields_to_expand = {
            # "timestep",  # Excluded: conflicts with step() function parameter
            "impratio_invsqrt",
            "tolerance",
            "ls_tolerance",
            "ccd_tolerance",
            "sleep_tolerance",
            "density",
            "viscosity",
            "gravity",
            "wind",
            "magnetic",
        }

        def tile(x: wp.array):
            if x.shape[0] == nworld:
                return x
            # Create new array with same shape but first dim multiplied by nworld
            new_shape = list(x.shape)
            new_shape[0] = nworld
            wp_array = {1: wp.array, 2: wp.array2d, 3: wp.array3d, 4: wp.array4d}[len(new_shape)]
            dst = wp_array(shape=new_shape, dtype=x.dtype, device=x.device)

            # Flatten arrays for kernel
            src_flat = x.flatten()
            dst_flat = dst.flatten()

            # Launch kernel to repeat data - one thread per destination element
            n_elems_per_world = dst_flat.shape[0] // nworld
            wp.launch(
                repeat_array_kernel,
                dim=dst_flat.shape[0],
                inputs=[src_flat, n_elems_per_world],
                outputs=[dst_flat],
                device=x.device,
            )
            return dst

        for field in mj_model.opt.__dataclass_fields__:
            if field in opt_fields_to_expand:
                array = getattr(mj_model.opt, field)
                setattr(mj_model.opt, field, tile(array))

    def _allocate_notify_model_changed_scratch(self) -> None:
        """Allocate reusable scratch for graph-capturable model updates."""
        # Constant refreshes must use published properties, not pending model edits.
        self._notify_body_flags = wp.clone(self.model.body_flags)
        # The body_gravity_scale correction a notification or reset last put in xfrc_applied.
        self._xfrc_gravity_correction = wp.zeros(
            (1 if self.use_mujoco_cpu else self.mjw_data.nworld, self.mjc_body_to_newton.shape[1]),
            dtype=wp.vec3,
            device=self.model.device,
        )
        self._notify_joint_armature = wp.clone(self.model.joint_armature)
        self._notify_joint_rest_q = wp.clone(self.model.joint_rest_q)
        if self._kinematic_weld_eq is not None:
            shape = (self.mjc_dof_to_newton_dof.shape[0], self.mj_model.nv)
            self._physical_dof_M0 = wp.zeros(shape, dtype=float, device=self.model.device)
        if self.mjc_actuator_ctrl_source is not None and self.mj_model.nv:
            # Any of these can gain a dampratio at runtime.
            direct = np.flatnonzero(
                (self.mjc_actuator_ctrl_source.numpy() == SolverMuJoCo.CtrlSource.CTRL_DIRECT)
                & (self.mjc_actuator_to_newton_actuator_idx.numpy() >= 0)
                & (self.mj_model.actuator_biastype == self._mujoco.mjtBias.mjBIAS_AFFINE)
            )
            if direct.size:
                self._dampratio_actuators = direct.tolist()
                self._dampratio_actuator_ids = wp.array(direct, dtype=wp.int32, device=self.model.device)
                self._allocate_dampratio_scratch()
                if not self.use_mujoco_cpu:
                    self._init_dampratio_invweight_actuators(direct)
        if not self.use_mujoco_cpu and self._kinematic_weld_eq is not None and self._notify_qpos_saved is None:
            self._notify_qpos_saved = wp.empty_like(self.mjw_data.qpos)
        solref = getattr(getattr(self.model, "mujoco", None), "solreflimit", None)
        self._joint_limit_solref_snapshot = wp.clone(solref) if solref is not None else None
        if not self.use_mujoco_cpu:
            # Retain the imported gain baseline, then track edits on-device.
            for name in ("_joint_limit_ke_snapshot", "_joint_limit_kd_snapshot", "_solreflimit_mode_snapshot"):
                snapshot = getattr(self, name)
                if snapshot is not None:
                    setattr(self, name, wp.array(snapshot, device=self.model.device))

        if not (self.has_connect_constraints or self.has_jnt_connect_constraints):
            return

        device = self.model.device
        self._notify_ref_q = wp.zeros(self.model.joint_coord_count, dtype=wp.float32, device=device)
        self._notify_ref_qd = wp.zeros(self.model.joint_dof_count, dtype=wp.float32, device=device)
        joint_child = self.model.joint_child.numpy()
        tree_joints = np.flatnonzero(self.model.joint_articulation.numpy() >= 0)
        body_tree_joint = np.full(self.model.body_count, -1, dtype=np.int32)
        body_tree_joint[joint_child[tree_joints]] = tree_joints
        self._body_tree_joint = wp.array(body_tree_joint, dtype=wp.int32, device=device)

        self.connect_constraint_X_rel = wp.zeros(self.mjc_eq_to_newton_eq.shape, dtype=wp.transform, device=device)

    def _update_solver_options(self, overridden_options: set[str] | None = None):
        """Update WORLD frequency solver options from Newton model to MuJoCo Warp.

        Called after tile() to update per-world option arrays in mjw_model.opt.
        Only updates WORLD frequency options; ONCE frequency options are already
        set on MjSpec before put_model() and shared across all worlds.

        Args:
            overridden_options: Set of option names that were overridden by constructor.
                These options should not be updated from model custom attributes.
        """
        if overridden_options is None:
            overridden_options = set()

        mujoco_attrs = getattr(self.model, "mujoco", None)
        nworld = self.model.world_count
        # A single MuJoCo world may simulate global entities; read its options from the global entry.
        option_rows = slice(nworld, nworld + 1) if self._option_world < 0 else slice(0, nworld)

        # Helper to get WORLD frequency option array or None
        def get_option(name: str):
            if name in overridden_options or not mujoco_attrs or not hasattr(mujoco_attrs, name):
                return None
            return getattr(mujoco_attrs, name)[option_rows]

        # Get all WORLD frequency scalar arrays
        newton_impratio = get_option("impratio")
        newton_tolerance = get_option("tolerance")
        newton_ls_tolerance = get_option("ls_tolerance")
        newton_ccd_tolerance = get_option("ccd_tolerance")
        newton_sleep_tolerance = get_option("sleep_tolerance")
        newton_density = get_option("density")
        newton_viscosity = get_option("viscosity")

        # Get WORLD frequency vector arrays
        newton_wind = get_option("wind")
        newton_magnetic = get_option("magnetic")

        # Skip kernel if all options are None
        if all(
            x is None
            for x in [
                newton_impratio,
                newton_tolerance,
                newton_ls_tolerance,
                newton_ccd_tolerance,
                newton_sleep_tolerance,
                newton_density,
                newton_viscosity,
                newton_wind,
                newton_magnetic,
            ]
        ):
            return

        wp.launch(
            update_solver_options_kernel,
            dim=nworld,
            inputs=[
                newton_impratio,
                newton_tolerance,
                newton_ls_tolerance,
                newton_ccd_tolerance,
                newton_sleep_tolerance,
                newton_density,
                newton_viscosity,
                newton_wind,
                newton_magnetic,
            ],
            outputs=[
                self.mjw_model.opt.impratio_invsqrt,
                self.mjw_model.opt.tolerance,
                self.mjw_model.opt.ls_tolerance,
                self.mjw_model.opt.ccd_tolerance,
                self.mjw_model.opt.sleep_tolerance,
                self.mjw_model.opt.density,
                self.mjw_model.opt.viscosity,
                self.mjw_model.opt.wind,
                self.mjw_model.opt.magnetic,
            ],
            device=self.model.device,
        )

    def _update_body_gravcomp(self) -> bool:
        """Write MuJoCo's gravcomp ``s * gravcomp`` from ``mujoco:gravcomp`` and the body gravity scales.

        Returns whether the model has ``mujoco:gravcomp``.
        """
        mujoco_attrs = getattr(self.model, "mujoco", None)
        gravcomp = getattr(mujoco_attrs, "gravcomp", None) if mujoco_attrs is not None else None
        if gravcomp is None or self.model.body_count == 0:
            return False
        wp.launch(
            update_body_gravcomp_kernel,
            dim=self.mjc_body_to_newton.shape,
            inputs=[self.mjc_body_to_newton, gravcomp, self.model.body_gravity_scale],
            outputs=[self.mjw_model.body_gravcomp],
            device=self.model.device,
        )
        return True

    def _update_xfrc_gravity_correction(self, world_mask: wp.array[wp.bool] | None = None, replace: bool = False):
        """Bring the body_gravity_scale correction in ``xfrc_applied`` up to date with the model.

        The applied forces it holds are kept, or cleared with ``replace``.
        """
        disableflags = self.mj_model.opt.disableflags if self.use_mujoco_cpu else self.mjw_model.opt.disableflags
        if self.use_mujoco_cpu:
            xfrc = wp.array(self.mj_data.xfrc_applied[None], dtype=wp.spatial_vector, device=self.model.device)
        else:
            xfrc = self.mjw_data.xfrc_applied
        wp.launch(
            update_xfrc_gravity_correction_kernel,
            dim=self._xfrc_gravity_correction.shape,
            inputs=[
                self.mjc_body_to_newton,
                self.model.body_flags,
                self.model.body_mass,
                self.model.body_gravity_scale,
                self.model.gravity,
                self._option_world,
                int(not disableflags & self._mujoco.mjtDisableBit.mjDSBL_GRAVITY),
                world_mask,
                replace,
            ],
            outputs=[xfrc, self._xfrc_gravity_correction],
            device=self.model.device,
        )
        if self.use_mujoco_cpu:
            self.mj_data.xfrc_applied[:] = xfrc.numpy()[0]

    def _update_model_inertial_properties(self):
        if self.model.body_count == 0:
            return

        # Get gravcomp if available
        mujoco_attrs = getattr(self.model, "mujoco", None)
        gravcomp = getattr(mujoco_attrs, "gravcomp", None) if mujoco_attrs is not None else None

        # Launch over MuJoCo bodies [nworld, nbody]
        nworld = self.mjc_body_to_newton.shape[0]
        nbody = self.mjc_body_to_newton.shape[1]

        wp.launch(
            update_body_mass_ipos_kernel,
            dim=(nworld, nbody),
            inputs=[
                self.mjc_body_to_newton,
                self.model.body_com,
                self.model.body_mass,
                gravcomp,
            ],
            outputs=[
                self.mjw_model.body_ipos,
                self.mjw_model.body_mass,
                self.mjw_model.body_gravcomp,
            ],
            device=self.model.device,
        )
        self._update_body_gravcomp()

        wp.launch(
            update_body_inertia_kernel,
            dim=(nworld, nbody),
            inputs=[
                self.mjc_body_to_newton,
                self.model.body_inertia,
            ],
            outputs=[self.mjw_model.body_inertia, self.mjw_model.body_iquat],
            device=self.model.device,
        )

    def _native_const_data(self):
        """Return scratch Data for ``mj_setConst``, which clears contacts and moves ``qpos`` to the reference pose."""
        if self._mj_const_data is None:
            self._mj_const_data = self._mujoco.MjData(self.mj_model)
        # Fixed roots are posed through the live mocap poses, not the model.
        self._mj_const_data.mocap_pos[:] = self.mj_data.mocap_pos
        self._mj_const_data.mocap_quat[:] = self.mj_data.mocap_quat
        return self._mj_const_data

    def _restore_native_data(self) -> None:
        """Recompute the live position-dependent Data from the updated model, like ``mujoco_warp.set_const``."""
        mujoco, m, d = self._mujoco, self.mj_model, self.mj_data
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_tendon(m, d)
        mujoco.mj_makeM(m, d)
        mujoco.mj_factorM(m, d)
        mujoco.mj_transmission(m, d)

    def _set_const_0(self, lock_kinematic: bool = True) -> None:
        """Recompute MuJoCo's qpos0-dependent model constants and resolve ``dampratio`` placeholders.

        MuJoCo resolves ``dampratio`` only when compiling, so Newton resolves it here from each world's
        physical inertia. With ``lock_kinematic``, kinematic root DOFs are locked with armature of
        ``KINEMATIC_LOCK_INERTIA_RATIO`` times their physical ``dof_M0`` in each world, so weld, contact,
        and limit regularization treat the roots as immovable. Stepping armature stays physical.
        """
        lock = lock_kinematic and self._kinematic_weld_eq is not None
        # set_const_0's inverse weights include the armature locking kinematic roots, so solve when roots may be locked.
        invweight = self._dampratio_invweight_ids is not None and (
            not lock or (bool(self._kinematic_roots_dynamic) and not self.model.device.is_capturing)
        )
        solve = [
            actuator
            for actuator in self._dampratio_actuators or ()
            if not invweight or actuator not in self._dampratio_invweight_actuators
        ]
        if lock or solve:
            self._update_physical_qpos0_inertia(lock, solve)
        if lock:
            self._update_dof_armature(lock=True)
        if self.use_mujoco_cpu:
            self.mj_model.dof_armature[:] = self.mjw_model.dof_armature.numpy()[0]
            self._mujoco.mj_setConst(self.mj_model, self._native_const_data())
        else:
            m = self.mjw_model
            groups = self._mujoco_warp.SetConstGroup
            self._mujoco_warp.set_const(m, self.mjw_data, groups=groups.KIN0 | groups.INERT0)
            if invweight:
                wp.launch(
                    resolve_actuator_dampratio_invweight_kernel,
                    dim=(self.mjw_data.nworld, self._dampratio_invweight_ids.shape[0]),
                    inputs=[
                        self._dampratio_invweight_ids,
                        self._dampratio_invweight_dofs,
                        self._dampratio_invweight_tendons,
                        self._actuator_dampratio,
                        m.actuator_gainprm,
                        m.actuator_gear,
                        m.dof_invweight0,
                        m.tendon_invweight0,
                    ],
                    outputs=[m.actuator_biasprm],
                    device=self.model.device,
                )
        if not lock:
            return
        self._update_dof_armature()
        if self.use_mujoco_cpu:
            self.mj_model.dof_armature[:] = self.mjw_model.dof_armature.numpy()[0]

    def _allocate_dampratio_scratch(self) -> None:
        """Allocate the published ``dampratio`` placeholders and the scratch to resolve them."""
        if self._actuator_dampratio is not None:
            return
        device = self.model.device
        shape = (self.mjw_model.actuator_biasprm.shape[0], self.mj_model.nu)
        self._actuator_dampratio = wp.zeros(shape, dtype=float, device=device)
        if not self.use_mujoco_cpu:
            self._dampratio_moment = wp.empty((self.mjw_data.nworld, self.mj_model.nv), dtype=float, device=device)
            self._dampratio_inv_mass_moment = wp.empty_like(self._dampratio_moment)
            if self._notify_qpos_saved is None:
                self._notify_qpos_saved = wp.empty_like(self.mjw_data.qpos)

    def _mark_inferred_weld_poses(self) -> None:
        """Mark each world's body welds without an authored relpose in ``eq_data[11]`` for ``set_const`` to infer.

        The compiler marks only the template world's welds, which ``put_model`` copies to every world.
        """
        relpose = getattr(getattr(self.model, "mujoco", None), "equality_constraint_relpose", None)
        if relpose is None or relpose.shape[0] == 0 or self.mjc_eq_to_newton_eq is None:
            return
        mujoco = self._mujoco
        weld = (self.mj_model.eq_type == mujoco.mjtEq.mjEQ_WELD) & (
            self.mj_model.eq_objtype == mujoco.mjtObj.mjOBJ_BODY
        )
        newton_eq = self.mjc_eq_to_newton_eq.numpy()
        mapped = weld & (newton_eq >= 0)
        infer = np.all(relpose.numpy()[:, 3:] == 0.0, axis=1)[np.maximum(newton_eq, 0)]
        eq_data = self.mjw_model.eq_data.numpy()
        eq_data[..., 11] = np.where(mapped, infer.astype(eq_data.dtype), eq_data[..., 11])
        self.mjw_model.eq_data.assign(eq_data)

    def _init_dampratio_invweight_actuators(self, actuators: np.ndarray) -> None:
        """Select actuators whose reflected inertia ``set_const_0`` already computes exactly.

        For hinge and slide joints and tendons, ``J M^-1 J^T`` is ``gear^2`` times ``dof_invweight0`` or
        ``tendon_invweight0``; ball and free joints average their DOFs' weights.
        """
        mujoco, m = self._mujoco, self.mj_model
        trntype, trnid = m.actuator_trntype[actuators], m.actuator_trnid[actuators, 0]
        joint = np.isin(trntype, (mujoco.mjtTrn.mjTRN_JOINT, mujoco.mjtTrn.mjTRN_JOINTINPARENT))
        joint[joint] = np.isin(m.jnt_type[trnid[joint]], (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE))
        tendon = trntype == mujoco.mjtTrn.mjTRN_TENDON
        selected = joint | tendon
        if not selected.any():
            return
        dofs = np.where(joint, m.jnt_dofadr[np.where(joint, trnid, 0)], -1)
        tendons = np.where(tendon, trnid, -1)
        device = self.model.device
        self._dampratio_invweight_actuators = frozenset(actuators[selected].tolist())
        self._dampratio_invweight_ids = wp.array(actuators[selected], dtype=wp.int32, device=device)
        self._dampratio_invweight_dofs = wp.array(dofs[selected], dtype=wp.int32, device=device)
        self._dampratio_invweight_tendons = wp.array(tendons[selected], dtype=wp.int32, device=device)

    def _update_physical_qpos0_inertia(self, lock: bool, dampratio_actuators: list[int]) -> None:
        """Evaluate the physical qpos0 inertia for kinematic root locking and ``dampratio`` damping.

        On MuJoCo Warp this assembles only the mass matrix, since a second ``set_const_0`` would double every
        constant refresh. The following ``set_const_0`` restores Data.
        """
        if self.use_mujoco_cpu:
            self.mj_model.dof_armature[:] = self.mjw_model.dof_armature.numpy()[0]
            if dampratio_actuators:
                self._resolve_dampratio_cpu(dampratio_actuators)
            if lock:
                # Native MuJoCo's constants are cheap.
                self._mujoco.mj_setConst(self.mj_model, self._native_const_data())
                self._physical_dof_M0.assign(np.broadcast_to(self.mj_model.dof_M0, self._physical_dof_M0.shape))
            return

        m, d = self.mjw_model, self.mjw_data
        wp.copy(self._notify_qpos_saved, d.qpos)
        wp.copy(d.qpos, m.qpos0)
        self._mujoco_warp.kinematics(m, d)
        self._mujoco_warp.com_pos(m, d)
        if m.ntendon:
            from mujoco_warp._src.smooth import tendon_armature

            self._mujoco_warp.tendon(m, d)
        self._mujoco_warp.crb(m, d)
        if m.ntendon:
            tendon_armature(m, d)
        if lock:
            wp.launch(
                mass_matrix_diagonal_kernel,
                dim=d.nworld,
                inputs=[m.M_rowadr, m.M_rownnz, d.M],
                outputs=[self._physical_dof_M0],
                device=self.model.device,
            )
        if dampratio_actuators:
            self._mujoco_warp.factor_m(m, d)
            self._mujoco_warp.transmission(m, d)
            moment, inv_mass_moment = self._dampratio_moment, self._dampratio_inv_mass_moment
            for actuator in dampratio_actuators:
                wp.launch(
                    copy_actuator_moment_kernel,
                    dim=d.nworld,
                    inputs=[actuator, d.moment_rownnz, d.moment_rowadr, d.moment_colind, d.actuator_moment],
                    outputs=[moment],
                    device=self.model.device,
                )
                self._mujoco_warp.solve_m(m, d, inv_mass_moment, moment)
                wp.launch(
                    resolve_actuator_dampratio_kernel,
                    dim=d.nworld,
                    inputs=[actuator, self._actuator_dampratio, m.actuator_gainprm, moment, inv_mass_moment],
                    outputs=[m.actuator_biasprm],
                    device=self.model.device,
                )
        wp.copy(d.qpos, self._notify_qpos_saved)

    def _resolve_dampratio_cpu(self, actuators: list[int]) -> None:
        """CPU counterpart of the ``dampratio`` resolution in :meth:`_update_physical_qpos0_inertia`."""
        mujoco = self._mujoco
        m, d = self.mj_model, self._native_const_data()
        ratio = self._actuator_dampratio.numpy()[0]
        actuators = [a for a in actuators if ratio[a] > 0.0]
        if not actuators:
            return
        d.qpos[:] = m.qpos0
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_tendon(m, d)
        mujoco.mj_makeM(m, d)
        mujoco.mj_factorM(m, d)
        mujoco.mj_transmission(m, d)
        moment = np.zeros((1, m.nv))
        inv_mass_moment = np.zeros((1, m.nv))
        for actuator in actuators:
            # Average over the actuator's force outputs, like MuJoCo's compiler.
            outputs = range(m.actuator_outadr[actuator], m.actuator_outadr[actuator] + m.actuator_outnum[actuator])
            inv_weight = 0.0
            for row in outputs:
                adr, nnz = d.moment_rowadr[row], d.moment_rownnz[row]
                moment[:] = 0.0
                moment[0, d.moment_colind[adr : adr + nnz]] = d.actuator_moment[adr : adr + nnz]
                mujoco.mj_solveM(m, d, inv_mass_moment, moment)
                inv_weight += float(moment[0] @ inv_mass_moment[0]) / len(outputs)
            inertia = 1.0 / inv_weight if inv_weight > FLOAT64_EPS else 0.0
            m.actuator_biasprm[actuator, 2] = (
                -ratio[actuator] * 2.0 * np.sqrt(m.actuator_gainprm[actuator, 0] * inertia)
            )

    def _update_dof_armature(self, lock: bool = False):
        """Publish Newton ``joint_armature`` to MuJoCo ``dof_armature``, optionally locking kinematic roots."""
        if self.model.joint_dof_count == 0 or self.mjc_dof_to_newton_dof is None:
            return
        wp.launch(
            update_dof_armature_kernel,
            dim=self.mjc_dof_to_newton_dof.shape,
            inputs=[
                self.mjc_dof_to_newton_dof,
                self._notify_joint_armature,
                self.newton_dof_to_body,
                self._notify_body_flags,
                self._physical_dof_M0 if lock else None,
                KINEMATIC_LOCK_INERTIA_RATIO,
            ],
            outputs=[self.mjw_model.dof_armature],
            device=self.model.device,
        )

    def _update_kinematic_weld_references(self):
        """Re-center active kinematic welds on their roots' current MuJoCo pose before a step."""
        if self._kinematic_weld_eq is None:
            return
        if self.use_mujoco_cpu:
            m, d = self.mj_model, self.mj_data
            eqs = self._kinematic_weld_eq_np[d.eq_active[self._kinematic_weld_eq_np]]
            if not eqs.size:
                return
            self._mujoco.mj_kinematics(m, d)
            body = m.eq_obj1id[eqs]
            jnt = m.body_jntadr[body]
            anchor = np.where((m.jnt_type[jnt] == self._mujoco.mjtJoint.mjJNT_FREE)[:, None], 0.0, m.jnt_pos[jnt])
            m.eq_data[eqs, 0:3] = d.xpos[body] + np.einsum("nij,nj->ni", d.xmat[body].reshape(-1, 3, 3), anchor)
            m.eq_data[eqs, 3:6] = anchor
            m.eq_data[eqs, 6:10] = d.xquat[body] * (1.0, -1.0, -1.0, -1.0)
            return
        m, d = self.mjw_model, self.mjw_data
        wp.launch(
            update_kinematic_weld_reference_kernel,
            dim=(d.nworld, self._kinematic_weld_eq.shape[0]),
            inputs=[
                self._kinematic_weld_eq,
                m.eq_obj1id,
                d.eq_active,
                m.body_jntadr,
                m.body_jntnum,
                m.body_pos,
                m.body_quat,
                m.jnt_type,
                m.jnt_qposadr,
                m.jnt_pos,
                m.jnt_axis,
                m.qpos0,
                d.qpos,
            ],
            outputs=[m.eq_data],
            device=self.model.device,
        )

    def _update_kinematic_weld_active(self, previous_flags: np.ndarray | None):
        """Validate body flags and weld exactly the kinematic roots.

        Args:
            previous_flags: The flags published before this notification, or ``None`` to skip host checks.
        """
        if previous_flags is None:
            self._kinematic_roots_dynamic = None
        else:
            kinematic = (self._notify_body_flags.numpy() & int(BodyFlags.KINEMATIC)) != 0
            if self._kinematic_roots_dynamic is not None:
                welded = self._kinematic_weld_body
                self._kinematic_roots_dynamic = not (kinematic[welded] if welded is not None else kinematic).any()
            switched = kinematic & ((previous_flags & int(BodyFlags.KINEMATIC)) == 0)
            mocap_roots = self._kinematic_mocap_root_bodies
            dynamic_mocap_root = np.flatnonzero(~kinematic & mocap_roots) if mocap_roots is not None else []
            if len(dynamic_mocap_root):
                raise ValueError(
                    f"Body {self.model.body_label[dynamic_mocap_root[0]]!r} cannot be dynamic: SolverMuJoCo drives "
                    "it as a MuJoCo mocap body in every world, because it is kinematic without mass or inertia in "
                    "some world or was kinematic in every world when the solver was created with "
                    "kinematic_root_mode='mocap'."
                )
            invalid = np.flatnonzero(kinematic & self._kinematic_unsupported_bodies)
            if invalid.size:
                body = int(invalid[0])
                if not self._root_bodies[body]:
                    raise ValueError(
                        f"Body {self.model.body_label[body]!r} cannot be kinematic: only root bodies, whose joint "
                        "parent is the world, can be kinematic."
                    )
                raise ValueError(
                    f"Body {self.model.body_label[body]!r} cannot be switched to kinematic: with "
                    "kinematic_switchable_roots=False, only roots kinematic when SolverMuJoCo is created can. Mark "
                    "the body kinematic before creating the solver, or pass kinematic_switchable_roots=True."
                )
            if self._kinematic_weld_disabled_by is not None and self._kinematic_weld_body is not None:
                welded = self._kinematic_weld_body.ravel()
                welded = welded[kinematic[welded]]
                if welded.size:
                    flag = self._kinematic_weld_disabled_by
                    raise ValueError(
                        f"Body {self.model.body_label[int(welded[0])]!r} cannot be kinematic: SolverMuJoCo holds "
                        f"kinematic roots with a weld constraint, which MuJoCo's '{flag}' disable flag turns off."
                        f" Enable the '{flag}' flag or make the body dynamic."
                    )
            if self._kinematic_weld_capacity is not None and self._kinematic_weld_body is not None:
                active = kinematic[self._kinematic_weld_body].sum(axis=1)
                newly_short = (active > self._kinematic_weld_capacity) & switched[self._kinematic_weld_body].any(axis=1)
                active = int(active[newly_short].max(initial=0))
                if active:
                    warnings.warn(
                        f"{active} kinematic roots in one world need {6 * active} weld constraint rows, but njmax only "
                        f"has room for {6 * self._kinematic_weld_capacity}; constraints may overflow. Mark these roots "
                        "kinematic before creating the solver or raise njmax.",
                        NewtonWarning,
                        stacklevel=_external_warning_stacklevel(),
                    )
        if self._kinematic_weld_eq is None:
            return
        wp.launch(
            update_kinematic_weld_active_kernel,
            dim=self._kinematic_weld_jnt.shape,
            inputs=[
                self._kinematic_weld_jnt,
                self._kinematic_weld_eq,
                self.model.joint_child,
                self._notify_body_flags,
            ],
            outputs=[self.mjw_data.eq_active],
            device=self.model.device,
        )

    def _update_joint_dof_friction_damping_properties(self):
        """Publish friction, damping, and their solver parameters with one scatter kernel."""
        if self.model.joint_dof_count == 0:
            return
        # Publish passive force parameters for every mapped MuJoCo DOF.
        mujoco_attrs = getattr(self.model, "mujoco", None)
        dof_solimp = getattr(mujoco_attrs, "solimpfriction", None) if mujoco_attrs is not None else None
        dof_solref = getattr(mujoco_attrs, "solreffriction", None) if mujoco_attrs is not None else None

        nworld = self.mjc_dof_to_newton_dof.shape[0]
        nv = self.mjc_dof_to_newton_dof.shape[1]
        wp.launch(
            update_dof_force_properties_kernel,
            dim=(nworld, nv),
            inputs=[
                self.mjc_dof_to_newton_dof,
                self.model.joint_friction,
                self.model.joint_damping,
                dof_solimp,
                dof_solref,
            ],
            outputs=[
                self.mjw_model.dof_frictionloss,
                self.mjw_model.dof_damping,
                self.mjw_model.dof_solimp,
                self.mjw_model.dof_solref,
            ],
            device=self.model.device,
        )

    def _update_joint_dof_force_properties(self):
        """Publish joint gains, stiffness, and limits without refreshing inertia or reference poses."""
        if self.model.joint_dof_count == 0:
            return
        if self.newton_dof_to_body is None:
            return

        # Update actuator gains for JOINT_TARGET mode actuators
        if self.mjc_actuator_ctrl_source is not None and self.mjc_actuator_to_newton_idx is not None:
            nu = self.mjc_actuator_ctrl_source.shape[0]
            nworld = self.mjw_model.actuator_biasprm.shape[0]
            dofs_per_world = self.model.joint_dof_count // nworld if nworld > 0 else self.model.joint_dof_count

            wp.launch(
                update_axis_properties_kernel,
                dim=(nworld, nu),
                inputs=[
                    self.mjc_actuator_ctrl_source,
                    self.mjc_actuator_to_newton_idx,
                    self.mjc_actuator_to_target_q_axis_idx,
                    self.model.joint_target_ke,
                    self.model.joint_target_kd,
                    self.model.joint_target_mode,
                    self._mjc_actuator_effort_limited,
                    self.model.joint_effort_limit,
                    dofs_per_world,
                ],
                outputs=[
                    self.mjw_model.actuator_biasprm,
                    self.mjw_model.actuator_gainprm,
                    self.mjw_model.actuator_forcerange,
                ],
                device=self.model.device,
            )

        mujoco_attrs = getattr(self.model, "mujoco", None)
        nworld = self.mjc_jnt_to_newton_dof.shape[0]

        # Update joint properties (limits, stiffness, solimp) per MuJoCo joint.
        solimplimit = getattr(mujoco_attrs, "solimplimit", None) if mujoco_attrs is not None else None
        joint_dof_limit_margin = getattr(mujoco_attrs, "limit_margin", None) if mujoco_attrs is not None else None
        joint_stiffness = self.model.joint_stiffness

        njnt = self.mjc_jnt_to_newton_dof.shape[1]
        wp.launch(
            update_jnt_properties_kernel,
            dim=(nworld, njnt),
            inputs=[
                self.mjc_jnt_to_newton_dof,
                self.model.joint_limit_lower,
                self.model.joint_limit_upper,
                self.model.joint_effort_limit,
                solimplimit,
                joint_stiffness,
                joint_dof_limit_margin,
                self.mjw_model.jnt_type,
                self.mjw_model.jnt_qposadr,
                self.mjw_model.qpos0,
            ],
            outputs=[
                self.mjw_model.jnt_solimp,
                self.mjw_model.jnt_stiffness,
                self.mjw_model.jnt_margin,
                self.mjw_model.jnt_range,
                self.mjw_model.jnt_actfrcrange,
            ],
            device=self.model.device,
        )
        # Limit solref is converted after any requested inertia refresh.

    def _update_joint_dof_configuration_properties(self):
        """Refresh reference poses and shift existing limit ranges by the reference change."""
        if self.model.joint_dof_count == 0 or self.newton_dof_to_body is None:
            return
        wp.copy(self._notify_joint_rest_q, self.model.joint_rest_q)
        mujoco_attrs = getattr(self.model, "mujoco", None)
        dof_ref = getattr(mujoco_attrs, "dof_ref", None)
        nworld = self.mjc_jnt_to_newton_dof.shape[0]
        wp.launch(
            update_jnt_reference_kernel,
            dim=self.mjc_jnt_to_newton_dof.shape,
            inputs=[
                self.mjc_jnt_to_newton_dof,
                self.mjw_model.jnt_type,
                self.mjw_model.jnt_qposadr,
                self.mjw_model.qpos0,
                dof_ref,
            ],
            outputs=[self.mjw_model.jnt_range],
            device=self.model.device,
        )

        # Sync qpos0 and qpos_spring from Newton model data before set_const.
        # set_const copies qpos0 → d.qpos and runs FK to compute derived fields,
        # so qpos0 must be correct before calling it.
        dof_ref = getattr(mujoco_attrs, "dof_ref", None) if mujoco_attrs is not None else None
        joints_per_world = self.model.joint_count // nworld
        bodies_per_world = self.model.body_count // nworld
        wp.launch(
            sync_qpos0_kernel,
            dim=(nworld, joints_per_world),
            inputs=[
                joints_per_world,
                bodies_per_world,
                self.model.joint_type,
                self.model.joint_q_start,
                self.model.joint_qd_start,
                self.model.joint_dof_dim,
                self.model.joint_child,
                self.model.joint_X_c,
                self.model.body_q,
                dof_ref,
                self._notify_joint_rest_q,
                self.mj_q_start,
            ],
            outputs=[
                self.mjw_model.qpos0,
                self.mjw_model.qpos_spring,
            ],
            device=self.model.device,
        )

    def _update_joint_properties(self):
        """Update MuJoCo joint positions, joint axes, and relative body transforms.

        For bodies attached by fixed joints, synchronize each world's joint frames.
        """
        if self.model.joint_count == 0:
            return

        # Pose mocap roots from the new joint frames; they have no MuJoCo joints.
        if self._jnt_mocap is not None:
            data = self.mj_data if self.use_mujoco_cpu else self.mjw_data
            self._update_mjc_data(data, self.model, write_state=False)

        if self._jointless_body_joints is not None:
            wp.launch(
                update_jointless_body_transforms_kernel,
                dim=self._jointless_body_joints.shape,
                inputs=[
                    self._jointless_body_ids,
                    self._jointless_body_joints,
                    self.model.joint_X_p,
                    self.model.joint_X_c,
                ],
                outputs=[self.mjw_model.body_pos, self.mjw_model.body_quat],
                device=self.model.device,
            )

        # Update joint positions, joint axes, and relative body transforms
        # Iterates over MuJoCo joints [world, jnt]
        if self.mjc_jnt_to_newton_jnt is not None and self.mjc_jnt_to_newton_jnt.shape[1] > 0:
            nworld = self.mjc_jnt_to_newton_jnt.shape[0]
            njnt = self.mjc_jnt_to_newton_jnt.shape[1]

            wp.launch(
                update_joint_transforms_kernel,
                dim=(nworld, njnt),
                inputs=[
                    self.mjc_jnt_to_newton_jnt,
                    self.mjc_jnt_to_newton_dof,
                    self.mjw_model.jnt_bodyid,
                    self.mjw_model.jnt_type,
                    # Newton model data (joint-indexed)
                    self.model.joint_X_p,
                    self.model.joint_X_c,
                    # Newton model data (DOF-indexed)
                    self.model.joint_axis,
                ],
                outputs=[
                    self.mjw_model.jnt_pos,
                    self.mjw_model.jnt_axis,
                    self.mjw_model.body_pos,
                    self.mjw_model.body_quat,
                ],
                device=self.model.device,
            )
            if self.use_mujoco_cpu:
                for name in ("jnt_pos", "jnt_axis", "body_pos", "body_quat"):
                    getattr(self.mj_model, name)[:] = getattr(self.mjw_model, name).numpy()[0]
        elif self._jointless_body_joints is not None and self.use_mujoco_cpu:
            self.mj_model.body_pos[:] = self.mjw_model.body_pos.numpy()[0]
            self.mj_model.body_quat[:] = self.mjw_model.body_quat.numpy()[0]

        # BALL spring rest is stored in the child joint frame.
        nworld = self.mjw_model.qpos_spring.shape[0]
        joints_per_world = self.model.joint_count // nworld
        wp.launch(
            sync_ball_qpos_spring_kernel,
            dim=(nworld, joints_per_world),
            inputs=[
                joints_per_world,
                self.model.joint_type,
                self.model.joint_q_start,
                self.model.joint_X_c,
                self._notify_joint_rest_q,
                self.mj_q_start,
            ],
            outputs=[self.mjw_model.qpos_spring],
            device=self.model.device,
        )

    @staticmethod
    def _build_ref_q(model: Model, ref_q: wp.array | None = None) -> wp.array:
        """Build the joint coordinates of the reference pose.

        MuJoCo references are applied at the solver boundary (``qpos = joint_q + ref``), so hinge, slide, and D6
        coordinates are zero here regardless of ``dof_ref``. FREE/DISTANCE joints retain their model coordinates,
        and BALL joints use the identity quaternion.

        Args:
            model: The Newton :class:`Model`.

        Returns:
            Reference joint coordinates [m or rad],
            ``wp.array[wp.float32]``, shape ``[joint_coord_count]``.
        """
        if ref_q is None:
            ref_q = wp.zeros(model.joint_coord_count, dtype=wp.float32, device=model.device)
        wp.launch(
            kernel=build_ref_q_kernel,
            dim=model.joint_count,
            inputs=[
                model.joint_type,
                model.joint_q,
                model.joint_q_start,
                model.joint_dof_dim,
            ],
            outputs=[
                ref_q,
            ],
            device=model.device,
        )
        return ref_q

    def _notify_connect_constraints_changed(
        self,
        update_anchor_rel_xform_at_ref_pose: bool,
        update_joint_anchors: bool,
    ):
        """Rewrite the anchors of all CONNECT rows (Newton constraints and loop joints) into ``eq_data``.

        Must run **after** ``mj_setConst``/``set_const_0``, which overwrite ``eq_data``.

        Args:
            update_anchor_rel_xform_at_ref_pose: Recompute the relative body
                poses at the reference pose (joint properties changed).
            update_joint_anchors: Publish edited loop-joint frames and axes.
        """
        if not (self.has_connect_constraints or self.has_jnt_connect_constraints):
            return

        model = self.model
        launch_args = {"dim": self.mjc_eq_to_newton_eq.shape, "device": model.device}
        # Models built without registering MuJoCo attributes have no ``mujoco`` namespace;
        # loop-joint connects then map no MuJoCo equality to a Newton row, so the kernels never read them.
        mujoco_attrs = getattr(model, "mujoco", None)
        eq_type = getattr(mujoco_attrs, "equality_constraint_type", None)

        if update_anchor_rel_xform_at_ref_pose:
            ref_q = SolverMuJoCo._build_ref_q(model, self._notify_ref_q)
            wp.launch(
                update_connect_constraint_rel_xform_at_qref_kernel,
                inputs=[
                    self.mjc_eq_to_newton_eq,
                    self.mjc_eq_to_newton_jnt,
                    eq_type,
                    getattr(mujoco_attrs, "equality_constraint_body1", None),
                    getattr(mujoco_attrs, "equality_constraint_body2", None),
                    self._body_tree_joint,
                    model.joint_type,
                    model.joint_parent,
                    model.joint_child,
                    model.joint_X_p,
                    model.joint_X_c,
                    model.joint_q_start,
                    model.joint_qd_start,
                    model.joint_dof_dim,
                    model.joint_axis,
                    ref_q,
                    self._notify_ref_qd,
                    update_joint_anchors,
                ],
                outputs=[self.connect_constraint_X_rel],
                **launch_args,
            )

        wp.launch(
            update_connect_constraint_anchors_kernel,
            inputs=[
                self.mjc_eq_to_newton_eq,
                self.mjc_eq_to_newton_jnt,
                eq_type,
                self.jnt_connect_hinge_side,
                model.joint_X_p,
                model.joint_axis,
                model.joint_qd_start,
                self.connect_constraint_X_rel,
                update_joint_anchors,
            ],
            outputs=[self.mjw_model.eq_data],
            **launch_args,
        )
        if self.use_mujoco_cpu:
            self.mj_model.eq_data[:] = self.mjw_model.eq_data.numpy()[0]

    def _update_geom_properties(self):
        """Update geom properties including collision radius, friction, and contact parameters in the MuJoCo model."""

        # Get number of geoms and worlds from MuJoCo model
        num_geoms = self.mj_model.ngeom
        if num_geoms == 0:
            return

        world_count = self.mjc_geom_to_newton_shape.shape[0]

        # Get custom attribute for geom_solimp
        mujoco_attrs = getattr(self.model, "mujoco", None)
        shape_geom_solimp = getattr(mujoco_attrs, "geom_solimp", None) if mujoco_attrs is not None else None
        shape_mjc_solref = getattr(mujoco_attrs, "solref", None) if mujoco_attrs is not None else None
        shape_mjc_solref_mode = getattr(mujoco_attrs, "solref_mode", None) if mujoco_attrs is not None else None

        # Shape-material force-space scaling is strictly opt-in (no
        # auto-promote, unlike joint limits from PR #2610): per-example
        # ``default_shape_cfg.ke``/``kd`` overrides are too common for a
        # ke-drift heuristic to be reliable. Set
        # ``model.mujoco.solref_mode[shape] = SOLREF_MODE_FORCE_SPACE``
        # explicitly to enable per-contact ``body_invweight0`` scaling.

        wp.launch(
            update_geom_properties_kernel,
            dim=(world_count, num_geoms),
            inputs=[
                self.model.shape_material_mu,
                self.model.shape_material_ke,
                self.model.shape_material_kd,
                self.model.shape_scale,
                self.model.shape_transform,
                self.mjc_geom_to_newton_shape,
                self.mjw_model.geom_type,
                self._mujoco.mjtGeom.mjGEOM_MESH,
                self._mujoco.mjtGeom.mjGEOM_HFIELD,
                self._mujoco.mjtGeom.mjGEOM_SPHERE,
                self._mujoco.mjtGeom.mjGEOM_CAPSULE,
                self._mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                self._mujoco.mjtGeom.mjGEOM_CYLINDER,
                self._mujoco.mjtGeom.mjGEOM_BOX,
                self.mjw_model.geom_dataid,
                self.mjw_model.mesh_pos,
                self.mjw_model.mesh_quat,
                self._shape_hfield_offset,
                self.model.shape_material_mu_torsional,
                self.model.shape_material_mu_rolling,
                self.model.shape_material_friction_mode,
                shape_geom_solimp,
                shape_mjc_solref,
                shape_mjc_solref_mode,
                self.model.shape_margin,
                self.model.shape_gap,
            ],
            outputs=[
                self.mjw_model.geom_friction,
                self.mjw_model.geom_solref,
                self.mjw_model.geom_size,
                self.mjw_model.geom_pos,
                self.mjw_model.geom_quat,
                self.mjw_model.geom_solimp,
                self.mjw_model.geom_gap,
                self.mjw_model.geom_margin,
                self.mjw_model.geom_aabb,
                self.mjw_model.geom_rbound,
            ],
            device=self.model.device,
        )
        if self.use_mujoco_cpu:
            for name in ("geom_friction", "geom_solref", "geom_solimp", "geom_margin", "geom_gap"):
                getattr(self.mj_model, name)[:] = getattr(self.mjw_model, name).numpy()[0]

    def _update_site_properties(self) -> None:
        """Update MuJoCo site poses and sizes from Newton shape properties.

        The CPU backend simulates one world and takes world 0's sizes.
        """
        if self.mj_model.nsite == 0:
            return

        wp.launch(
            update_site_properties_kernel,
            dim=(self.mjw_data.nworld, self.mj_model.nsite),
            inputs=[
                self.model.shape_transform,
                self.model.shape_scale,
                self.mjc_site_to_newton_shape,
            ],
            outputs=[
                self.mjw_model.site_pos,
                self.mjw_model.site_quat,
                self.mjw_model.site_size,
            ],
            device=self.model.device,
        )

        if self.use_mujoco_cpu:
            self.mj_model.site_pos[:] = self.mjw_model.site_pos[0].numpy()
            self.mj_model.site_quat[:] = self.mjw_model.site_quat[0].numpy()
            self.mj_model.site_size[:] = self.mjw_model.site_size[0].numpy()
            # Runtime edits invalidate the compiler's shared-frame shortcut.
            self.mj_model.site_sameframe[:] = self._mujoco.mjtSameFrame.mjSAMEFRAME_NONE

    def _publish_joint_limit_properties(self):
        """Retain notified limit parameters and promote edited MJCF-default gains."""
        if self.model.joint_dof_count == 0:
            return
        attrs = getattr(self.model, "mujoco", None)
        joint_limit_solref_mode = getattr(attrs, "solreflimit_mode", None)
        if self.use_mujoco_cpu:
            joint_limit_ke_np = self.model.joint_limit_ke.numpy()
            joint_limit_kd_np = self.model.joint_limit_kd.numpy()
            solref_mode_np = joint_limit_solref_mode.numpy() if joint_limit_solref_mode is not None else None

            if (
                solref_mode_np is not None
                and self._solreflimit_mode_snapshot is not None
                and self._joint_limit_ke_snapshot is not None
                and self._joint_limit_kd_snapshot is not None
                and solref_mode_np.shape == self._solreflimit_mode_snapshot.shape
                and joint_limit_ke_np.shape == self._joint_limit_ke_snapshot.shape
                and joint_limit_kd_np.shape == self._joint_limit_kd_snapshot.shape
            ):
                gains_edited = (joint_limit_ke_np != self._joint_limit_ke_snapshot) | (
                    joint_limit_kd_np != self._joint_limit_kd_snapshot
                )
                edited_defaults = (
                    (solref_mode_np == SOLREF_MODE_MJCF_DEFAULT)
                    & (self._solreflimit_mode_snapshot == SOLREF_MODE_MJCF_DEFAULT)
                    & gains_edited
                )
                if np.any(edited_defaults):
                    solref_mode_np = np.array(solref_mode_np, copy=True)
                    solref_mode_np[edited_defaults] = SOLREF_MODE_FORCE_SPACE
                    joint_limit_solref_mode.assign(solref_mode_np.astype(np.int32, copy=False))

            self._joint_limit_ke_snapshot = np.array(joint_limit_ke_np, copy=True)
            self._joint_limit_kd_snapshot = np.array(joint_limit_kd_np, copy=True)
            self._solreflimit_mode_snapshot = (
                np.array(solref_mode_np, copy=True) if solref_mode_np is not None else None
            )

        elif joint_limit_solref_mode is not None:
            wp.launch(
                update_joint_limit_solref_mode_kernel,
                dim=self.model.joint_dof_count,
                inputs=[
                    self.model.joint_limit_ke,
                    self.model.joint_limit_kd,
                    joint_limit_solref_mode,
                    self._joint_limit_ke_snapshot,
                    self._joint_limit_kd_snapshot,
                    self._solreflimit_mode_snapshot,
                ],
                device=self.model.device,
            )

        else:
            wp.copy(self._joint_limit_ke_snapshot, self.model.joint_limit_ke)
            wp.copy(self._joint_limit_kd_snapshot, self.model.joint_limit_kd)
        if self._joint_limit_solref_snapshot is not None:
            wp.copy(self._joint_limit_solref_snapshot, attrs.solreflimit)

    def _update_solref_from_invweight0(self):
        """Scale joint-limit ``jnt_solref`` using ``dof_invweight0`` and ``jnt_solimp``.

        MuJoCo's limit-constraint solver computes an effective stiffness
        ``k_eff = k / (invweight * (1 - dmax))`` where ``invweight`` is the
        owning DOF's ``dof_invweight0`` and ``dmax = solimp[1]``. Newton's
        user-facing ``joint_limit_ke``/``joint_limit_kd`` are force-space
        quantities, so ``jnt_solref`` has to be pre-scaled by
        ``dof_invweight0 * (1 - dmax)`` for the downstream ``k_eff`` to
        match the user's configured force-space stiffness and damping.

        MJCF import stores authored ``solreflimit`` values separately in
        ``mujoco.solreflimit``. When present, those raw MuJoCo values are
        forwarded unchanged so imported MuJoCo assets keep native dynamics.
        Joints that rely on MuJoCo's implicit default ``(0.02, 1.0)`` keep that
        native default until ``joint_limit_ke`` / ``joint_limit_kd`` are changed.

        Run after publishing ``jnt_solimp`` and after any requested constant
        recomputation, using only the last published limit parameters.
        Force-only notifications reuse the cached ``dof_invweight0``; inertia
        and configuration updates refresh it via ``set_const_0`` / ``mj_setConst`` first.

        ``geom_solref`` is **not** scaled the same way: MuJoCo mixes the
        two contacting geoms' ``solref`` linearly in ``(timeconst,
        dampratio)`` space, which is non-linear in ``(ke, kd)``. Pre-scaling
        by ``body_invweight0 * (1 - dmax)`` works for a single dynamic
        geom but destroys the stiffness of dynamic-vs-static contacts,
        because the static geom keeps ``factor = 1`` and the mixed
        stiffness collapses. Shape-material contact stiffness therefore
        stays on MuJoCo's existing (unscaled) pathway.
        """
        njnt = self.mjc_jnt_to_newton_dof.shape[1]
        if njnt == 0 or self.model.joint_limit_ke is None:
            return

        joint_limit_solref = self._joint_limit_solref_snapshot
        joint_limit_solref_mode = self._solreflimit_mode_snapshot

        # Validate authored RAW ``mujoco.solreflimit`` values once per notify.
        # MuJoCo's solref domain is ``(timeconst > 0, dampratio > 0)`` for the
        # standard interpretation or ``(< 0, < 0)`` for the direct
        # stiffness/damping mode; mixed signs or a single zero component
        # silently disable the limit or trigger divide-by-zero in MuJoCo's
        # ``k_eff = 1/(τ²·ζ²)``. Surface the misconfiguration once via a
        # warning so users can correct the authored value; the kernel cannot
        # warn from inside Warp. The all-zero ``(0, 0)`` solref is the
        # documented MuJoCo "inherit the model default" sentinel and is
        # forwarded verbatim, so it is intentionally excluded here -- matching
        # the MJCF importer, which preserves it without warning.
        if (
            joint_limit_solref_mode is not None
            and joint_limit_solref is not None
            and not self._raw_solreflimit_validated
            and not self.model.device.is_capturing
        ):
            mode_np = joint_limit_solref_mode if self.use_mujoco_cpu else joint_limit_solref_mode.numpy()
            raw_np = joint_limit_solref.numpy()
            raw_mask = mode_np == SOLREF_MODE_RAW
            if np.any(raw_mask):
                # ``(0, 0)`` is the MuJoCo inherit-default sentinel, not a
                # misconfiguration; flag only a single zero or mixed signs.
                invalid = solref_invalid_mask(raw_np[raw_mask])
                if np.any(invalid):
                    bad = np.flatnonzero(raw_mask)[invalid]
                    warnings.warn(
                        f"Authored mujoco.solreflimit has invalid components at DOF indices "
                        f"{bad.tolist()}: expected two same-sign non-zero values; MuJoCo will "
                        "silently misbehave (divide-by-zero or disabled limit) until corrected.",
                        NewtonWarning,
                        stacklevel=2,
                    )
            # One-shot guard: avoids warning every step for the steady-state
            # callers. The flag is re-armed only by ``notify_model_changed``
            # for joint force updates (including the legacy broad flag), where
            # ``mujoco.solreflimit`` reassignments arrive; other
            # ``need_const_0`` notifies (BODY_INERTIAL_PROPERTIES, etc.) do
            # not reset it because they cannot change the authored solreflimit
            # values themselves. Capture skips validation and leaves it pending
            # until the next eager solref update.
            self._raw_solreflimit_validated = True

        if self.use_mujoco_cpu:
            joint_limit_ke = self._joint_limit_ke_snapshot
            joint_limit_kd = self._joint_limit_kd_snapshot
            joint_limit_solref_np = joint_limit_solref.numpy() if joint_limit_solref is not None else None
            joint_limit_solref_mode_np = joint_limit_solref_mode
            jnt_to_newton_dof = self.mjc_jnt_to_newton_dof.numpy()[0]
            jnt_solref = np.array(self.mj_model.jnt_solref, dtype=np.float64, copy=True)

            mode_present = joint_limit_solref_mode_np is not None
            for mjc_jnt, newton_dof in enumerate(jnt_to_newton_dof):
                if newton_dof < 0:
                    continue

                solref_mode = int(joint_limit_solref_mode_np[newton_dof]) if mode_present else SOLREF_MODE_FORCE_SPACE
                if joint_limit_solref_np is not None:
                    raw_solref = joint_limit_solref_np[newton_dof]
                    if mode_present:
                        if solref_mode == SOLREF_MODE_RAW:
                            jnt_solref[mjc_jnt] = raw_solref
                            continue
                    else:
                        if np.any(raw_solref != 0.0):
                            jnt_solref[mjc_jnt] = raw_solref
                            continue

                if solref_mode == SOLREF_MODE_MJCF_DEFAULT:
                    jnt_solref[mjc_jnt] = DEFAULT_LIMIT_SOLREF
                    continue

                ke = float(joint_limit_ke[newton_dof])
                kd = float(joint_limit_kd[newton_dof])
                if ke <= 0.0 or kd <= 0.0:
                    # Restore MuJoCo's compiled default so a zero-gain
                    # configuration matches a fresh model with no authored
                    # ``solreflimit``. A ``(ke>0, kd=0)`` pair would otherwise
                    # produce an infinite time constant in the positive
                    # solref conversion.
                    jnt_solref[mjc_jnt] = DEFAULT_LIMIT_SOLREF
                    continue

                dof_idx = int(self.mj_model.jnt_dofadr[mjc_jnt])
                invw = float(self.mj_model.dof_invweight0[dof_idx])
                dmax = float(self.mj_model.jnt_solimp[mjc_jnt][1])
                factor = invw * (1.0 - dmax) if invw > 0.0 and dmax < 1.0 else 1.0
                direct_stiffness = max(ke * factor, FLOAT64_EPS)
                direct_damping = max(kd * factor, FLOAT64_EPS)
                solref = convert_solref(direct_stiffness, direct_damping, 1.0, 1.0)
                jnt_solref[mjc_jnt] = (float(solref[0]), float(solref[1]))

            self.mj_model.jnt_solref[:] = jnt_solref
            self.mjw_model.jnt_solref.assign(jnt_solref.reshape(1, njnt, 2))
            return

        nworld = self.mjc_jnt_to_newton_dof.shape[0]
        wp.launch(
            update_jnt_solref_from_invweight0_kernel,
            dim=(nworld, njnt),
            inputs=[
                self.mjc_jnt_to_newton_dof,
                self._joint_limit_ke_snapshot,
                self._joint_limit_kd_snapshot,
                joint_limit_solref,
                joint_limit_solref_mode,
                self.mjw_model.jnt_dofadr,
                self.mjw_model.dof_invweight0,
                self.mjw_model.jnt_solimp,
            ],
            outputs=[self.mjw_model.jnt_solref],
            device=self.model.device,
        )

    def _update_tendon_limit_gains(self):
        """Apply force gains using tendon inverse inertia refreshed by ``set_const_0``."""
        if self.mjc_tendon_to_newton_tendon is None or self.mj_model.ntendon == 0:
            return
        if self.use_mujoco_cpu:
            self.mjw_model.tendon_invweight0.assign(self.mj_model.tendon_invweight0.reshape(1, -1))
        attrs = self.model.mujoco
        wp.launch(
            update_tendon_limit_gains_kernel,
            dim=self.mjc_tendon_to_newton_tendon.shape,
            inputs=[
                self.mjc_tendon_to_newton_tendon,
                attrs.tendon_solref_limit_mode,
                attrs.tendon_limit_ke,
                attrs.tendon_limit_kd,
                attrs.tendon_solref_limit,
                attrs.tendon_range,
                self.mjw_model.tendon_invweight0,
                self.mjw_model.tendon_solimp_lim,
            ],
            outputs=[self.mjw_model.tendon_solref_lim, self.mjw_model.tendon_range],
            device=self.model.device,
        )
        if self.use_mujoco_cpu:
            self.mj_model.tendon_solref_lim[:] = self.mjw_model.tendon_solref_lim.numpy()[0]
            self.mj_model.tendon_range[:] = self.mjw_model.tendon_range.numpy()[0]

    def _update_pair_properties(self):
        """Update MuJoCo contact pair properties from Newton custom attributes.

        Updates the randomizable pair properties (solref, solreffriction, solimp,
        margin, gap, friction) for explicit contact pairs defined in the model.
        """
        npair = self.mj_model.npair
        if npair == 0:
            return

        # Get custom attributes for pair properties
        mujoco_attrs = getattr(self.model, "mujoco", None)
        if mujoco_attrs is None:
            return

        pair_solref = getattr(mujoco_attrs, "pair_solref", None)
        pair_solreffriction = getattr(mujoco_attrs, "pair_solreffriction", None)
        pair_solimp = getattr(mujoco_attrs, "pair_solimp", None)
        # Restore pair margin/gap at runtime: the spec carries only template-world
        # values, so per-world variance must be reapplied.
        pair_margin = getattr(mujoco_attrs, "pair_margin", None)
        pair_gap = getattr(mujoco_attrs, "pair_gap", None)
        pair_friction = getattr(mujoco_attrs, "pair_friction", None)

        # Only launch kernel if at least one attribute is defined
        if any(
            attr is not None
            for attr in [pair_solref, pair_solreffriction, pair_solimp, pair_margin, pair_gap, pair_friction]
        ):
            # Rows resolve through the mjc_pair_to_newton_pair mapping built at
            # conversion time, which records the Newton row that produced each
            # compiled pair. A stride cannot express a layout that mixes
            # per-world and global rows.
            if self.mjc_pair_to_newton_pair is None:
                return

            world_count = self.mjw_data.nworld

            wp.launch(
                update_pair_properties_kernel,
                dim=(world_count, npair),
                inputs=[
                    self.mjc_pair_to_newton_pair,
                    pair_solref,
                    pair_solreffriction,
                    pair_solimp,
                    pair_margin,
                    pair_gap,
                    pair_friction,
                ],
                outputs=[
                    self.mjw_model.pair_solref,
                    self.mjw_model.pair_solreffriction,
                    self.mjw_model.pair_solimp,
                    self.mjw_model.pair_margin,
                    self.mjw_model.pair_gap,
                    self.mjw_model.pair_friction,
                ],
                device=self.model.device,
            )
            if self.use_mujoco_cpu:
                for field in ("solref", "solreffriction", "solimp", "margin", "gap", "friction"):
                    getattr(self.mj_model, f"pair_{field}")[:] = getattr(self.mjw_model, f"pair_{field}").numpy()[0]

    def _update_derived_pair_properties(self, *, sync_cpu: bool = False):
        """Refresh generated pairs using the automatic MuJoCo material rules."""
        if self._derived_pair_kernel is None:
            return
        m = self.mjw_model
        wp.launch(
            self._derived_pair_kernel,
            dim=(m.pair_solref.shape[0], len(self._generated_pair_ids)),
            inputs=[
                self._generated_pair_ids,
                m.pair_geom1,
                m.pair_geom2,
                m.geom_condim,
                m.geom_priority,
                m.geom_solref,
                m.geom_solimp,
                m.geom_friction,
                m.geom_adhesion,
                m.geom_margin,
                m.geom_gap,
                m.pair_dim,
                m.pair_solref,
                m.pair_solreffriction,
                m.pair_solimp,
                m.pair_adhesion,
                m.pair_friction,
                m.pair_margin,
                m.pair_gap,
            ],
            device=self.model.device,
        )
        if self.use_mujoco_cpu or sync_cpu:
            for name in (
                "pair_solref",
                "pair_solreffriction",
                "pair_solimp",
                "pair_adhesion",
                "pair_friction",
                "pair_margin",
                "pair_gap",
            ):
                getattr(self.mj_model, name)[:] = getattr(m, name)[0].numpy()

    def _update_model_properties(self):
        """Update model properties including gravity in the MuJoCo model."""
        if self.use_mujoco_cpu:
            self.mj_model.opt.gravity[:] = np.array([*self.model.gravity.numpy()[self._option_world]])
        else:
            if hasattr(self, "mjw_data"):
                wp.launch(
                    kernel=update_model_properties_kernel,
                    dim=self.mjw_data.nworld,
                    inputs=[
                        self.model.gravity,
                        self._option_world,
                    ],
                    outputs=[
                        self.mjw_model.opt.gravity,
                    ],
                    device=self.model.device,
                )

    def _update_eq_properties(self):
        """Update equality constraint properties in the MuJoCo model.

        Updates:

        - eq_solref/eq_solimp from MuJoCo custom attributes (if set)
        - eq_data from model.mujoco equality_constraint_anchor, equality_constraint_relpose,
          equality_constraint_polycoef, equality_constraint_torquescale
        - eq_active from model.mujoco equality_constraint_enabled

        .. note::

            This update affects Newton equality rows, including MuJoCo equalities
            that were projected to loop joints during import.
            Generic loop closures synthesized directly from loop joints are updated
            by the joint-connect path."""
        if _equality_constraint_count(self.model) == 0:
            return

        neq = self.mj_model.neq
        if neq == 0:
            return

        world_count = self.mjc_eq_to_newton_eq.shape[0]

        # Get custom attributes for eq_solref and eq_solimp
        mujoco_attrs = getattr(self.model, "mujoco", None)
        eq_solref = getattr(mujoco_attrs, "eq_solref", None) if mujoco_attrs is not None else None
        eq_solimp = getattr(mujoco_attrs, "eq_solimp", None) if mujoco_attrs is not None else None

        if eq_solref is not None or eq_solimp is not None:
            wp.launch(
                update_eq_properties_kernel,
                dim=(world_count, neq),
                inputs=[
                    self.mjc_eq_to_newton_eq,
                    eq_solref,
                    eq_solimp,
                ],
                outputs=[
                    self.mjw_model.eq_solref,
                    self.mjw_model.eq_solimp,
                ],
                device=self.model.device,
            )

        # Update eq_data and eq_active from namespaced Newton equality constraint properties
        wp.launch(
            update_eq_data_and_active_kernel,
            dim=(world_count, neq),
            inputs=[
                self.mjc_eq_to_newton_eq,
                self.model.mujoco.equality_constraint_type,
                self.model.mujoco.equality_constraint_anchor,
                self.model.mujoco.equality_constraint_relpose,
                self.model.mujoco.equality_constraint_polycoef,
                self.model.mujoco.equality_constraint_torquescale,
                self.model.mujoco.equality_constraint_enabled,
            ],
            outputs=[
                self.mjw_model.eq_data,
                self.mjw_data.eq_active,
            ],
            device=self.model.device,
        )

    def _update_mimic_eq_properties(self):
        """Update mimic properties in the MuJoCo model.

        Updates:

        - Joint-owned equality data from :attr:`Model.joint_mimic_coeffs`.

        Maps mimic relationships to MuJoCo mjEQ_JOINT equality constraints
        using the polycoef representation: q1 = coef0 + coef1 * q2.
        """
        neq = self.mj_model.neq
        if neq == 0:
            return

        if self.mjc_eq_to_newton_joint_mimic is not None:
            world_count = self.mjc_eq_to_newton_joint_mimic.shape[0]
            wp.launch(
                update_joint_mimic_eq_data_kernel,
                dim=(world_count, neq),
                inputs=[
                    self.mjc_eq_to_newton_joint_mimic,
                    self.model.joint_mimic_coeffs,
                ],
                outputs=[self.mjw_model.eq_data],
                device=self.model.device,
            )

    def _update_tendon_properties(self):
        """Update fixed tendon properties in the MuJoCo model.

        Updates tendon stiffness, damping, frictionloss, range, margin, solref, solimp,
        armature, and actfrcrange from Newton custom attributes.
        """
        if self.mjc_tendon_to_newton_tendon is None:
            return

        ntendon = self.mj_model.ntendon
        if ntendon == 0:
            return

        world_count = self.mjc_tendon_to_newton_tendon.shape[0]

        # Get custom attributes for tendons
        mujoco_attrs = getattr(self.model, "mujoco", None)
        if mujoco_attrs is None:
            return

        # Get tendon custom attributes (may be None if not defined)
        # Note: tendon_springlength is NOT updated at runtime because it has special
        # initialization semantics in MuJoCo (value -1.0 means auto-compute from initial state).
        tendon_stiffness = getattr(mujoco_attrs, "tendon_stiffness", None)
        tendon_damping = getattr(mujoco_attrs, "tendon_damping", None)
        tendon_frictionloss = getattr(mujoco_attrs, "tendon_frictionloss", None)
        tendon_range = getattr(mujoco_attrs, "tendon_range", None)
        tendon_margin = getattr(mujoco_attrs, "tendon_margin", None)
        tendon_solref_limit = getattr(mujoco_attrs, "tendon_solref_limit", None)
        tendon_solimp_limit = getattr(mujoco_attrs, "tendon_solimp_limit", None)
        tendon_solref_friction = getattr(mujoco_attrs, "tendon_solref_friction", None)
        tendon_solimp_friction = getattr(mujoco_attrs, "tendon_solimp_friction", None)
        tendon_armature = getattr(mujoco_attrs, "tendon_armature", None)
        tendon_actfrcrange = getattr(mujoco_attrs, "tendon_actuator_force_range", None)

        wp.launch(
            update_tendon_properties_kernel,
            dim=(world_count, ntendon),
            inputs=[
                self.mjc_tendon_to_newton_tendon,
                tendon_stiffness,
                tendon_damping,
                tendon_frictionloss,
                tendon_range,
                tendon_margin,
                tendon_solref_limit,
                tendon_solimp_limit,
                tendon_solref_friction,
                tendon_solimp_friction,
                tendon_armature,
                tendon_actfrcrange,
            ],
            outputs=[
                self.mjw_model.tendon_stiffness,
                self.mjw_model.tendon_damping,
                self.mjw_model.tendon_frictionloss,
                self.mjw_model.tendon_range,
                self.mjw_model.tendon_margin,
                self.mjw_model.tendon_solref_lim,
                self.mjw_model.tendon_solimp_lim,
                self.mjw_model.tendon_solref_fri,
                self.mjw_model.tendon_solimp_fri,
                self.mjw_model.tendon_armature,
                self.mjw_model.tendon_actfrcrange,
            ],
            device=self.model.device,
        )

        if self.use_mujoco_cpu:
            self.mj_model.tendon_damping[:] = self.mjw_model.tendon_damping.numpy()[0]
            self.mj_model.tendon_range[:] = self.mjw_model.tendon_range.numpy()[0]
            self.mj_model.tendon_margin[:] = self.mjw_model.tendon_margin.numpy()[0]
            self.mj_model.tendon_solimp_lim[:] = self.mjw_model.tendon_solimp_lim.numpy()[0]
            self.mj_model.tendon_armature[:] = self.mjw_model.tendon_armature.numpy()[0]
            self.mj_model.tendon_stiffness[:] = self.mjw_model.tendon_stiffness.numpy()[0]
            self.mj_model.tendon_frictionloss[:] = self.mjw_model.tendon_frictionloss.numpy()[0]
            self.mj_model.tendon_solref_lim[:] = self.mjw_model.tendon_solref_lim.numpy()[0]
            self.mj_model.tendon_solref_fri[:] = self.mjw_model.tendon_solref_fri.numpy()[0]
            self.mj_model.tendon_solimp_fri[:] = self.mjw_model.tendon_solimp_fri.numpy()[0]
            self.mj_model.tendon_actfrcrange[:] = self.mjw_model.tendon_actfrcrange.numpy()[0]

    def _resolve_joint_springdamper(self, spec: Any) -> None:
        """Consume imported time constants [s] and damping ratios into per-world core gains."""
        springdamper = getattr(getattr(self.model, "mujoco", None), "dof_springdamper", None)
        if springdamper is None:
            return
        ratios = springdamper.numpy()
        unresolved = np.all(ratios > 0.0, axis=1)
        if not np.any(unresolved):
            return

        mapping = self.mjc_dof_to_newton_dof.numpy()
        unresolved[mapping[mapping >= 0]] = False
        if np.any(unresolved):
            dof = np.flatnonzero(unresolved)[0]
            joint = np.searchsorted(self.model.joint_qd_start.numpy(), dof, side="right") - 1
            label = self.model.joint_label[joint]
            world = self.model.joint_world.numpy()[joint]
            raise ValueError(
                f"springdamper on joint {label!r} (Newton world {world}) requires a corresponding MuJoCo DOF"
            )
        ratios = ratios.copy()

        locked = self._kinematic_weld_eq is not None and np.any(
            self._notify_body_flags.numpy() & int(BodyFlags.KINEMATIC)
        )
        refresh_inertia = locked or (self.use_mujoco_cpu and mapping.shape[0] > 1)
        if refresh_inertia:
            # Native CPU constants cover only world 0. Evaluate physical inertia in the existing batched model.
            self._update_dof_armature()
            groups = self._mujoco_warp.SetConstGroup
            self._mujoco_warp.set_const(self.mjw_model, self.mjw_data, groups=groups.KIN0 | groups.INERT0)
        if self.use_mujoco_cpu and mapping.shape[0] == 1 and not locked:
            invweight = self.mj_model.dof_invweight0[None, :]
        else:
            invweight = self.mjw_model.dof_invweight0.numpy().copy()
        if locked:
            self._set_const_0()
        if refresh_inertia:
            self._notify_connect_constraints_changed(False, False)

        stiffness = self.model.joint_stiffness.numpy().copy()
        damping = self.model.joint_damping.numpy().copy()
        starts = self.mj_model.jnt_dofadr
        minval = self._mujoco.mjMINVAL
        for joint, start in enumerate(starts):
            end = starts[joint + 1] if joint + 1 < len(starts) else self.mj_model.nv
            indices = mapping[:, start:end]
            pairs = ratios[np.maximum(indices, 0)]
            enabled = np.all(indices >= 0, axis=1) & np.any(np.all(pairs > 0.0, axis=2), axis=1)
            inconsistent = enabled & np.any(pairs != pairs[:, :1], axis=(1, 2))
            if np.any(inconsistent):
                world = np.flatnonzero(inconsistent)[0]
                newton_joint = self.mjc_jnt_to_newton_jnt.numpy()[world, joint]
                label = self.model.joint_label[newton_joint]
                raise ValueError(
                    f"springdamper must be uniform across all DOFs of joint {label!r} (MuJoCo world {world})"
                )
            if not np.any(enabled):
                continue
            timeconst, dampratio = pairs[enabled, 0].T
            # Match MuJoCo's joint-wise averaging and minimum denominators, including BALL joints.
            inertia = (end - start) / np.maximum(minval, np.sum(invweight[enabled, start:end], axis=1))
            selected = indices[enabled]
            stiffness[selected] = (inertia / np.maximum(minval, (timeconst * dampratio) ** 2))[:, None]
            damping[selected] = (2.0 * inertia / np.maximum(minval, timeconst))[:, None]
            ratios[selected] = 0.0
            if enabled[0]:
                spec.joints[joint].stiffness[0] = float(stiffness[indices[0, 0]])
                spec.joints[joint].damping[0] = float(damping[indices[0, 0]])
        self.model.joint_stiffness.assign(stiffness)
        self.model.joint_damping.assign(damping)
        springdamper.assign(ratios)
        self.notify_model_changed(ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
        if not self.use_mujoco_cpu:
            self.mj_model.jnt_stiffness[:] = self.mjw_model.jnt_stiffness.numpy()[0]
            # The native host model applies actuator damping separately.
            dofs = mapping[0]
            mapped = dofs >= 0
            self.mj_model.dof_damping[mapped] = damping[dofs[mapped]]

    def _resolve_joint_target_damping(self, spec: Any, position_source_rows: dict[int, int]) -> None:
        """Resolve imported damping once, after publishing each world's inertia and gains."""
        attrs = getattr(self.model, "mujoco", None)
        actuator_biasprm = getattr(attrs, "actuator_biasprm", None)
        if actuator_biasprm is None or self.mjc_actuator_to_newton_actuator_idx is None or self.mj_model.nv == 0:
            return
        biasprm = actuator_biasprm.numpy()
        if not np.any(biasprm[:, 2] > 0.0):
            return

        dofs = self.mjc_actuator_to_newton_idx.numpy()
        sources = self.mjc_actuator_ctrl_source.numpy()
        source_rows = self.mjc_actuator_to_newton_actuator_idx.numpy()
        source_dofs = attrs.actuator_trnid.numpy()[:, 0]
        nworld = self.mjw_data.nworld
        dofs_per_world = self.model.joint_dof_count // nworld
        kd = self.model.joint_target_kd.numpy().reshape(nworld, dofs_per_world)
        modes = self.model.joint_target_mode.numpy()
        damping = []
        for actuator, dof in enumerate(dofs):
            if sources[actuator] != SolverMuJoCo.CtrlSource.JOINT_TARGET or dof < 0 or source_rows[actuator] < 0:
                continue
            # Ball axes share the imported actuator's base DOF and damping ratio.
            source_dof = int(source_dofs[source_rows[actuator]])
            # Native CPU MuJoCo only simulates the template world.
            for world in range(1 if self.use_mujoco_cpu else nworld):
                global_dof = world * dofs_per_world + int(dof)
                row = position_source_rows.get(world * dofs_per_world + source_dof)
                if row is None or modes[global_dof] != JointTargetMode.POSITION:
                    continue
                if biasprm[row, 2] > 0.0:
                    damping.append((world, actuator, dof, row, biasprm[row, 2]))
        if not damping:
            return

        # Resolve once through the constants refresh, which then keeps resolving only direct actuators.
        self._allocate_dampratio_scratch()
        ratio = self._actuator_dampratio.numpy()
        for world, actuator, dof, _, r in damping:
            ratio[world, actuator] = r if kd[world, dof] == 0.0 else 0.0
        self._actuator_dampratio.assign(ratio)
        direct = self._dampratio_actuators
        self._dampratio_actuators = sorted({*(direct or ()), *(actuator for _, actuator, *_ in damping)})
        try:
            self.notify_model_changed(ModelFlags.ACTUATOR_PROPERTIES)
        finally:
            self._dampratio_actuators = direct

        bias = self.mjw_model.actuator_biasprm.numpy()
        if self.use_mujoco_cpu:
            bias[0] = self.mj_model.actuator_biasprm
        for world, actuator, dof, row, _ in damping:
            ratio[world, actuator] = 0.0
            if kd[world, dof] == 0.0:
                kd[world, dof] = -bias[world, actuator, 2]
            # Consume the placeholder so rebuilding a solver respects later kd edits, including zero.
            biasprm[row, 2] = -kd[world, dof]
            if world == 0:
                spec.actuators[actuator].biasprm[2] = -kd[world, dof]
        self._actuator_dampratio.assign(ratio)
        self.mjw_model.actuator_biasprm.assign(bias)
        self.mj_model.actuator_biasprm[:] = bias[0]
        self.model.joint_target_kd.assign(kd.reshape(-1))
        actuator_biasprm.assign(biasprm)

    def _update_actuator_properties(self):
        """Update actuator properties in the MuJoCo model.

        JOINT_TARGET gains come from joint arrays; control and authored force ranges come from actuator attributes.
        """
        if self.mjc_actuator_ctrl_source is None or self.mjc_actuator_to_newton_actuator is None:
            return

        nu = self.mjc_actuator_ctrl_source.shape[0]
        if nu == 0:
            return

        mujoco_attrs = getattr(self.model, "mujoco", None)
        if mujoco_attrs is None:
            return

        actuator_gainprm = getattr(mujoco_attrs, "actuator_gainprm", None)
        actuator_biasprm = getattr(mujoco_attrs, "actuator_biasprm", None)
        actuator_dynprm = getattr(mujoco_attrs, "actuator_dynprm", None)
        actuator_ctrl_type = getattr(mujoco_attrs, "ctrl_type", None)
        actuator_ctrlrange = getattr(mujoco_attrs, "actuator_ctrlrange", None)
        actuator_forcerange = getattr(mujoco_attrs, "actuator_forcerange", None)
        actuator_actrange = getattr(mujoco_attrs, "actuator_actrange", None)
        actuator_gear = getattr(mujoco_attrs, "actuator_gear", None)
        actuator_cranklength = getattr(mujoco_attrs, "actuator_cranklength", None)
        if (
            actuator_gainprm is None
            or actuator_biasprm is None
            or actuator_dynprm is None
            or actuator_ctrl_type is None
            or actuator_ctrlrange is None
            or actuator_forcerange is None
            or actuator_actrange is None
            or actuator_gear is None
            or actuator_cranklength is None
        ):
            return

        nworld = self.mjw_model.actuator_biasprm.shape[0]

        wp.launch(
            update_actuator_properties_kernel,
            dim=(nworld, nu),
            inputs=[
                self.mjc_actuator_ctrl_source,
                self.mjc_actuator_to_newton_actuator,
                actuator_ctrl_type,
                actuator_gainprm,
                actuator_biasprm,
                actuator_dynprm,
                actuator_ctrlrange,
                actuator_forcerange,
                getattr(mujoco_attrs, "actuator_has_forcerange", None),
                actuator_actrange,
                actuator_gear,
                actuator_cranklength,
            ],
            outputs=[
                self.mjw_model.actuator_gainprm,
                self.mjw_model.actuator_biasprm,
                self.mjw_model.actuator_dynprm,
                self.mjw_model.actuator_ctrlrange,
                self.mjw_model.actuator_forcerange,
                self.mjw_model.actuator_actrange,
                self.mjw_model.actuator_gear,
                self.mjw_model.actuator_cranklength,
            ],
            device=self.model.device,
        )
        if self._dampratio_actuator_ids is not None:
            # Publish direct actuators' dampratio; constants refreshes resolve it into biasprm.
            wp.launch(
                capture_actuator_dampratio_kernel,
                dim=(nworld, self._dampratio_actuator_ids.shape[0]),
                inputs=[self._dampratio_actuator_ids, self.mjw_model.actuator_gainprm, self.mjw_model.actuator_biasprm],
                outputs=[self._actuator_dampratio],
                device=self.model.device,
            )

    def _option_worlds(self, model: Model, separate_worlds: bool) -> np.ndarray:
        """Return the ``WORLD``-frequency entries MuJoCo reads, one per MuJoCo world."""
        if separate_worlds:
            return np.arange(model.world_count)
        return np.array([self._option_world])

    def _validate_model_for_separate_worlds(self, model: Model, particle_world: np.ndarray) -> None:
        """Validate that the Newton model is compatible with MuJoCo's separate_worlds mode.

        MuJoCo's separate_worlds mode creates identical copies of a single MuJoCo model
        for each Newton world. This requires:
        1. All worlds have the same number of bodies, joints, equality constraints,
           mimic constraints and contact pairs
        2. Entity types match across corresponding entities in each world
        3. Corresponding joints have the same linear/angular DOF counts in each world
        4. Global world (-1) only contains static shapes (no bodies, joints, or constraints)
        5. Actuator layouts, template-only properties, and high-level DC-motor parameters match across worlds
        6. Flex particle properties, elements, materials, and authored flexes match across worlds

        A ``mujoco:pair_*`` row is compiled only when its ``pair_world`` is the
        template world or global, so a row owned by one world alone is rejected here
        rather than dropped for the others at runtime.

        Args:
            model: The Newton model to validate.
            particle_world: World index of each particle, or empty without flexes.

        Raises:
            ValueError: If the model is not compatible with separate_worlds mode.
        """
        world_count = model.world_count

        # Check that we have at least one world
        if world_count == 0:
            raise ValueError(
                "SolverMuJoCo with separate_worlds=True requires at least one world (world_count >= 1). "
                "Found world_count=0 (all entities in global world -1)."
            )

        body_world = model.body_world.numpy()
        joint_world = model.joint_world.numpy()
        # Models built without registering MuJoCo attributes have no ``mujoco`` namespace;
        # with it, finalize() publishes zero-length equality arrays, so guard on the count.
        mujoco_attrs = getattr(model, "mujoco", None)
        eq_constraint_world = (
            mujoco_attrs.equality_constraint_world.numpy()
            if _equality_constraint_count(model) > 0
            else np.empty(0, dtype=np.int32)
        )
        # Pair rows mark world ownership the same way (``-1`` is global), and only
        # global or template rows are compiled, so rows owned by a single world
        # would be silently dropped for every other world.
        pair_count = model.custom_frequency_counts.get("mujoco:pair", 0)
        pair_world = mujoco_attrs.pair_world.numpy() if pair_count > 0 else np.empty(0, dtype=np.int32)

        # --- Check global world restrictions (always, regardless of world_count) ---
        # No bodies in global world
        global_bodies = np.where(body_world == -1)[0]
        if len(global_bodies) > 0:
            body_names = [model.body_label[i] for i in global_bodies[:3]]
            msg = f"Global world (-1) cannot contain bodies. Found {len(global_bodies)} body(ies) with world == -1"
            if body_names:
                msg += f": {body_names}"
            raise ValueError(msg)

        # No joints in global world
        global_joints = np.where(joint_world == -1)[0]
        if len(global_joints) > 0:
            joint_names = [model.joint_label[i] for i in global_joints[:3]]
            msg = f"Global world (-1) cannot contain joints. Found {len(global_joints)} joint(s) with world == -1"
            if joint_names:
                msg += f": {joint_names}"
            raise ValueError(msg)

        # No equality constraints in global world
        global_constraints = np.where(eq_constraint_world == -1)[0]
        if len(global_constraints) > 0:
            msg = f"Global world (-1) cannot contain equality constraints. Found {len(global_constraints)} constraint(s) with world == -1"
            raise ValueError(msg)

        if np.any(particle_world == -1):
            raise ValueError("Global world (-1) cannot contain particles.")

        # Skip homogeneity checks for single-world models
        if world_count <= 1:
            return

        actuator_world_attribute = getattr(mujoco_attrs, "actuator_world", None)
        if actuator_world_attribute is not None:
            # Group once in actuator order; these fields are not batched by MuJoCo-Warp.
            actuator_world = actuator_world_attribute.numpy()
            rows = np.flatnonzero((actuator_world >= 0) & (actuator_world < world_count))
            row_counts = np.bincount(actuator_world[rows], minlength=world_count)
            if np.any(row_counts != row_counts[0]):
                raise ValueError("SolverMuJoCo requires matching actuator layouts across worlds.")
            rows = rows[np.argsort(actuator_world[rows], kind="stable")].reshape(world_count, row_counts[0])
            for name in ("actuator_damping", "actuator_dampingpoly", "actuator_armature", "actuator_ctrlspec"):
                attribute = getattr(mujoco_attrs, name, None)
                if attribute is not None:
                    values = attribute.numpy()[rows]
                    if np.any(values != values[0]):
                        raise ValueError(
                            "SolverMuJoCo requires identical actuator template parameters "
                            f"(mujoco:{name}) across worlds."
                        )
            dcmotor.validate_worlds(model, rows, dcmotor_type=SolverMuJoCo.CtrlType.DCMOTOR)

        # --- Check entity count homogeneity ---
        # Count entities per world (excluding global shapes)
        non_global_pairs = pair_world[pair_world >= 0]

        for entity_name, world_arr in [
            ("bodies", body_world),
            ("joints", joint_world),
            ("equality constraints", eq_constraint_world),
            ("contact pairs", non_global_pairs),
            ("particles", particle_world),
        ]:
            # Use bincount for O(n) counting instead of O(n * world_count) loop
            if len(world_arr) == 0:
                continue
            counts = np.bincount(world_arr.astype(np.int64), minlength=world_count)
            # Vectorized check: all counts must equal the first
            if not np.all(counts == counts[0]):
                # Find first mismatch for error message (only on failure path)
                expected = counts[0]
                mismatched = np.where(counts != expected)[0]
                w = mismatched[0]
                raise ValueError(
                    f"SolverMuJoCo requires homogeneous worlds. "
                    f"World 0 has {expected} {entity_name}, but world {w} has {counts[w]}."
                )

        # Particle bodies and flexes are built from the template world, so every world needs the
        # same particle properties, and the same elements, materials, and authored flexes over its
        # own particles.
        if len(particle_world):
            active = model.particle_flags.numpy() & int(ParticleFlags.ACTIVE) != 0
            particles = np.column_stack(
                (model.particle_mass.numpy(), model.particle_radius.numpy(), active, self._flex_particles)
            )
            particles[~self._flex_particles, :3] = 0.0  # Particles without a flex body are not converted.
            particles = particles[np.argsort(particle_world, kind="stable")].reshape(world_count, -1, 4)
            differs = np.any(particles != particles[0], axis=(1, 2))
            if np.any(differs):
                raise ValueError(
                    "SolverMuJoCo requires homogeneous worlds. The particle masses, radii, or active "
                    f"flags in world {np.argmax(differs)} differ from world 0."
                )
            particle_start = model.particle_world_start.numpy()
            for name, (dim, attribute, _, field) in flex.ELEMENTS.items():
                indices = getattr(model, field)
                if indices is None or indices.size == 0:
                    continue
                elems = indices.numpy().reshape(-1, dim + 1)
                worlds = particle_world[elems[:, 0]]
                owner = getattr(mujoco_attrs, attribute, None)
                owner = owner.numpy() if owner is not None else np.full(len(elems), -1)
                owned = owner >= 0
                # Authored flexes are compared by their row offset within the world and their settings.
                first_row = np.full(world_count, np.iinfo(np.int32).max)
                np.minimum.at(first_row, worlds[owned], owner[owned])
                row = np.where(owned, owner - first_row[worlds], -1)
                columns = [elems - particle_start[worlds][:, None], row]
                if name == "springs":
                    columns += [model.spring_stiffness.numpy(), model.spring_damping.numpy()]
                else:
                    # Only the Lame parameters of tetrahedron and triangle materials are converted.
                    columns.append(getattr(model, field.replace("indices", "materials")).numpy()[:, :2])
                if owned.any():
                    for setting in flex.FLEX_ATTRIBUTES.keys() - {"label"}:
                        values = getattr(mujoco_attrs, f"flex_{setting}").numpy()[np.maximum(owner, 0)]
                        columns.append(np.where(owned[:, None], values.reshape(len(elems), -1), 0))
                layout = np.column_stack(columns)
                counts = np.bincount(worlds, minlength=world_count)
                if np.all(counts == counts[0]):
                    layout = layout[np.argsort(worlds, kind="stable")].reshape(world_count, counts[0], -1)
                    differs = np.any(layout != layout[0], axis=(1, 2))
                else:
                    differs = counts != counts[0]
                if np.any(differs):
                    raise ValueError(
                        f"SolverMuJoCo requires homogeneous worlds. The {name}, their materials, or their flexes "
                        f"in world {np.argmax(differs)} differ from world 0."
                    )

        # --- Check type matching across worlds (vectorized) ---
        # Load type arrays lazily - only when needed for validation
        joints_per_world = model.joint_count // world_count
        if joints_per_world > 0:
            joint_type = model.joint_type.numpy()
            joint_types_2d = joint_type.reshape(world_count, joints_per_world)
            # Vectorized mismatch check: compare all rows to first row
            mismatches = joint_types_2d != joint_types_2d[0]
            if np.any(mismatches):
                # Find first mismatch position using vectorized operations
                j = np.argmax(np.any(mismatches, axis=0))
                types = joint_types_2d[:, j]
                raise ValueError(
                    f"SolverMuJoCo requires homogeneous worlds. "
                    f"Joint types mismatch at position {j}: world 0 has type {types[0]}, "
                    f"but other worlds have types {types[1:].tolist()}."
                )

            # Check dofs in addition to types as D6 joints can differ in their number of dofs
            joint_dof_dim = model.joint_dof_dim.numpy()
            joint_dof_dim_3d = joint_dof_dim.reshape(world_count, joints_per_world, 2)
            mismatches = np.any(joint_dof_dim_3d != joint_dof_dim_3d[0], axis=2)
            if np.any(mismatches):
                j = int(np.argmax(np.any(mismatches, axis=0)))
                dims = joint_dof_dim_3d[:, j]
                raise ValueError(
                    f"SolverMuJoCo requires homogeneous worlds. "
                    f"Joint DOF counts mismatch at position {j}: world 0 has "
                    f"{dims[0].tolist()} (linear, angular) DOFs, "
                    f"but other worlds have {dims[1:].tolist()}."
                )

            bodies_per_world = model.body_count // world_count
            for name in ("joint_parent", "joint_child"):
                bodies = getattr(model, name).numpy().reshape(world_count, joints_per_world)
                local_bodies = np.where(bodies >= 0, bodies % bodies_per_world, -1)
                mismatch = local_bodies != local_bodies[0]
                if np.any(mismatch):
                    world, joint = np.argwhere(mismatch)[0]
                    raise ValueError(
                        f"SolverMuJoCo requires matching {name}: world {world}, joint {joint} "
                        f"references body {local_bodies[world, joint]}, expected {local_bodies[0, joint]}."
                    )

            joint_mimic_joint = model.joint_mimic_joint.numpy().reshape(world_count, joints_per_world)
            world_joint_offsets = np.arange(world_count, dtype=np.int32)[:, None] * joints_per_world
            normalized_mimic_joint = np.where(joint_mimic_joint >= 0, joint_mimic_joint - world_joint_offsets, -1)
            mismatches = normalized_mimic_joint != normalized_mimic_joint[0]
            if np.any(mismatches):
                joint = int(np.argmax(np.any(mismatches, axis=0)))
                references = normalized_mimic_joint[:, joint]
                raise ValueError(
                    "SolverMuJoCo requires homogeneous worlds. "
                    f"Mimic reference mismatch at joint position {joint}: world 0 references "
                    f"{references[0]}, but other worlds reference {references[1:].tolist()}."
                )

        constraints_per_world = (_equality_constraint_count(model) // world_count) if world_count > 0 else 0
        if constraints_per_world > 0:
            eq_constraint_type = mujoco_attrs.equality_constraint_type.numpy()
            constraint_types_2d = eq_constraint_type.reshape(world_count, constraints_per_world)
            # Vectorized mismatch check
            mismatches = constraint_types_2d != constraint_types_2d[0]
            if np.any(mismatches):
                c = np.argmax(np.any(mismatches, axis=0))
                types = constraint_types_2d[:, c]
                raise ValueError(
                    f"SolverMuJoCo requires homogeneous worlds. "
                    f"Equality constraint types mismatch at position {c}: world 0 has type {types[0]}, "
                    f"but other worlds have types {types[1:].tolist()}."
                )

            # Joint equalities export world 0's joint names, so later worlds must target the same joints and DoFs.
            dofs_per_world = model.joint_dof_count // world_count
            for key, per_world in (
                ("equality_constraint_joint1", joints_per_world),
                ("equality_constraint_joint2", joints_per_world),
                ("equality_constraint_joint1_dof", dofs_per_world),
                ("equality_constraint_joint2_dof", dofs_per_world),
            ):
                refs = getattr(mujoco_attrs, key, None)
                if refs is None or per_world == 0:
                    continue
                refs = refs.numpy().reshape(world_count, constraints_per_world)
                worlds = np.arange(world_count)[:, None]
                if np.any((refs >= 0) & (refs // per_world != worlds)):
                    world, c = np.argwhere((refs >= 0) & (refs // per_world != worlds))[0]
                    raise ValueError(
                        f"Equality constraint {key.removeprefix('equality_constraint_')} at position {c} of world "
                        f"{world} references index {refs[world, c]} of another world."
                    )
                local_refs = np.where(refs >= 0, refs % per_world, -1)
                mismatches = local_refs != local_refs[0]
                if np.any(mismatches):
                    c = int(np.argmax(np.any(mismatches, axis=0)))
                    raise ValueError(
                        "SolverMuJoCo requires homogeneous worlds. "
                        f"Equality constraint {key.removeprefix('equality_constraint_')} mismatch at position {c}: "
                        f"world 0 references {local_refs[0, c]}, but other worlds reference "
                        f"{local_refs[1:, c].tolist()}."
                    )

            # Tendon equalities export world 0's tendon names, so later worlds must target the same tendons.
            tendon_world = getattr(mujoco_attrs, "tendon_world", None)
            tendon_world = tendon_world.numpy() if tendon_world is not None else np.empty(0, dtype=np.int32)
            # Index of each tendon within its world; global tendons keep a world-independent key.
            order = np.argsort(tendon_world, kind="stable")
            sorted_world = tendon_world[order]
            tendon_key = np.empty(len(tendon_world), dtype=np.int64)
            tendon_key[order] = np.arange(len(tendon_world)) - np.searchsorted(sorted_world, sorted_world)
            tendon_key = np.where(tendon_world < 0, -2 - np.arange(len(tendon_world)), tendon_key)
            for key in ("equality_constraint_tendon1", "equality_constraint_tendon2"):
                tendon_refs = getattr(mujoco_attrs, key, None)
                if tendon_refs is None or len(tendon_world) == 0:
                    continue
                tendon_refs = tendon_refs.numpy().reshape(world_count, constraints_per_world)
                tendon_refs = np.where(tendon_refs >= 0, tendon_key[np.maximum(tendon_refs, 0)], -1)
                mismatches = tendon_refs != tendon_refs[0]
                if np.any(mismatches):
                    c = int(np.argmax(np.any(mismatches, axis=0)))
                    raise ValueError(
                        "SolverMuJoCo requires homogeneous worlds. "
                        f"Equality constraint {key.removeprefix('equality_constraint_')} mismatch at position {c}: "
                        f"world 0 references tendon {tendon_refs[0, c]}, "
                        f"but other worlds reference {tendon_refs[1:, c].tolist()}."
                    )

        mujoco_attrs = getattr(model, "mujoco", None)
        tendon_world_attr = getattr(mujoco_attrs, "tendon_world", None)
        tendon_joint_attr = getattr(mujoco_attrs, "tendon_joint", None)
        if (
            world_count > 1
            and tendon_world_attr is not None
            and tendon_joint_attr is not None
            and len(tendon_joint_attr)
        ):
            tw_np = tendon_world_attr.numpy()
            ttype_attr = getattr(mujoco_attrs, "tendon_type", None)
            ttype_np = ttype_attr.numpy() if ttype_attr is not None else np.zeros(len(tw_np), dtype=np.int32)
            t_adr_np = mujoco_attrs.tendon_joint_adr.numpy()
            t_num_np = mujoco_attrs.tendon_joint_num.numpy()
            t_jnt_np = tendon_joint_attr.numpy()
            t_dof_attr = getattr(mujoco_attrs, "tendon_joint_dof", None)
            t_dof_np = (
                t_dof_attr.numpy()
                if (t_dof_attr is not None and len(t_dof_attr) == len(t_jnt_np))
                else np.full(len(t_jnt_np), -1, dtype=np.int32)
            )
            t_coef_attr = getattr(mujoco_attrs, "tendon_coef", None)
            t_coef_np = (
                t_coef_attr.numpy()
                if (t_coef_attr is not None and len(t_coef_attr) == len(t_jnt_np))
                else np.zeros(len(t_jnt_np), dtype=np.float32)
            )
            jtype_np = model.joint_type.numpy()
            qd_start_np = model.joint_qd_start.numpy()
            dofs_per_world = model.joint_dof_count // world_count
            per_world_tendon_slot = [0] * world_count
            per_world_tendons: list[list[tuple[int, tuple[tuple[int, int, float], ...]]]] = [
                [] for _ in range(world_count)
            ]
            for t_idx in range(len(tw_np)):
                tw = int(tw_np[t_idx])
                if tw < 0:
                    continue
                slot = -1
                if 0 <= tw < world_count:
                    slot = per_world_tendon_slot[tw]
                    per_world_tendon_slot[tw] += 1
                if int(ttype_np[t_idx]) != 0:
                    continue
                start = int(t_adr_np[t_idx])
                count = int(t_num_np[t_idx])
                tendon_wraps: list[tuple[int, int, float]] = []
                if start >= 0 and count > 0 and start + count <= len(t_jnt_np):
                    for j_idx in range(start, start + count):
                        nj = int(t_jnt_np[j_idx])
                        dof = int(t_dof_np[j_idx])
                        if nj >= 0 and joints_per_world > 0 and nj // joints_per_world != tw:
                            raise ValueError(
                                f"Fixed tendon {t_idx} joint entry {j_idx} of world {tw} references joint {nj} "
                                "of another world."
                            )
                        if dof >= 0 and dofs_per_world > 0 and dof // dofs_per_world != tw:
                            raise ValueError(
                                f"Fixed tendon {t_idx} joint entry {j_idx} of world {tw} references DoF {dof} "
                                "of another world."
                            )
                        if 0 <= tw < world_count:
                            resolved_dof = dof
                            if (
                                resolved_dof < 0
                                and 0 <= nj < len(jtype_np)
                                and int(jtype_np[nj]) in (JointType.PRISMATIC, JointType.REVOLUTE)
                                and 0 <= nj < len(qd_start_np) - 1
                                and int(qd_start_np[nj + 1]) - int(qd_start_np[nj]) == 1
                            ):
                                resolved_dof = int(qd_start_np[nj])
                            local_j = nj % joints_per_world if (nj >= 0 and joints_per_world > 0) else nj
                            local_d = (
                                resolved_dof % dofs_per_world if (resolved_dof >= 0 and dofs_per_world > 0) else -1
                            )
                            tendon_wraps.append((local_j, local_d, float(t_coef_np[j_idx])))
                if 0 <= tw < world_count:
                    per_world_tendons[tw].append((slot, tuple(tendon_wraps)))
            if any(per_world_tendons):
                for w in range(1, world_count):
                    if per_world_tendons[w] != per_world_tendons[0] or (
                        per_world_tendon_slot[w] != per_world_tendon_slot[0]
                    ):
                        raise ValueError(
                            "SolverMuJoCo requires homogeneous worlds. "
                            f"Fixed tendon layout, joint/DoF targets, or coefficients in world {w} differ from world 0."
                        )
