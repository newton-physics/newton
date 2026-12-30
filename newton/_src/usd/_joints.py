# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Parse USD joint descriptions and add their joints to a builder."""

from __future__ import annotations

import logging
import math
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

from ..core._warnings import _external_warning_stacklevel
from ..core.types import MAXVAL
from ..exceptions import NewtonWarning
from ..sim.builder import ModelBuilder
from ..sim.enums import JointTargetMode, JointType
from ..sim.model import Model
from . import utils as usd
from ._resolution_policy import (
    _resolve_newton_limit_kd,
    _resolve_newton_limit_ke,
    _shift_joint_limits_for_reference,
)
from .schema_resolver import PrimType
from .schemas import _mjc_angle_scale

if TYPE_CHECKING:
    from pxr import Usd, UsdPhysics

    from ..core.types import Axis
    from ._resolution_policy import _UsdJointProperties
    from .schema_resolver import SchemaResolverManager

logger = logging.getLogger(__name__)

AttributeFrequency = Model.AttributeFrequency


def _endpoints_swapped(joint_desc: UsdPhysics.JointDesc, body_index_map: dict[str, int]) -> bool:
    """Return whether the importer swaps a joint's ends, making physics:body0 the child.

    The ends are swapped when physics:body1 is not an imported rigid body, for example when
    it is empty (the world) or a static prim.

    Args:
        joint_desc: The joint description.
        body_index_map: The map from body prim path to body index used to resolve the joint.

    Returns:
        ``True`` if the joint's ends are swapped.
    """
    return body_index_map.get(str(joint_desc.body1), -1) == -1


def _resolve_scalar_spring(
    prim: Usd.Prim,
    is_revolute: bool,
    builder: ModelBuilder,
    joint_properties: _UsdJointProperties,
    physics_scene_prim: Usd.Prim | None,
    custom_attrs: dict[str, Any],
) -> tuple[float, float | None, float]:
    """Resolve scalar stiffness, rest coordinate and reference offset in Newton units."""
    resolver = joint_properties.resolver
    legacy_stiffness = custom_attrs.pop("mujoco:dof_passive_stiffness", None)
    legacy_springref = custom_attrs.pop("mujoco:dof_springref", None)
    stiffness = resolver.get_value(
        prim,
        PrimType.JOINT,
        "stiffness",
        default=builder.default_joint_cfg.stiffness if legacy_stiffness is None else legacy_stiffness,
    )
    springref = resolver.get_value(prim, PrimType.JOINT, "springref", default=None)
    ref = resolver.get_value(prim, PrimType.JOINT, "ref", default=None)
    angle_scale = _mjc_angle_scale(physics_scene_prim) if is_revolute else 1.0
    # Registered custom values have already passed through their unit transformers.
    if springref is not None:
        springref = float(springref) * angle_scale
    else:
        springref = legacy_springref
    ref = custom_attrs.get("mujoco:dof_ref", None if ref is None else float(ref) * angle_scale)
    rest_q = builder.default_joint_cfg.rest_q
    if springref is not None or ref is not None:
        rest_q = float(springref or 0.0) - float(ref or 0.0)
    ref = float(ref or 0.0)
    return stiffness, rest_q, ref


def has_initial_joint_position(R: SchemaResolverManager, joint_prim: Usd.Prim) -> bool:
    """Whether a revolute or prismatic joint prim authors an initial position.

    Only the key that matches the joint kind counts, as in :func:`parse_joint`. Unauthored
    keys resolve to schema defaults, so this checks which resolver supplied the value.
    """
    from pxr import UsdPhysics

    if joint_prim.IsA(UsdPhysics.RevoluteJoint):
        key = "angular_position"
    elif joint_prim.IsA(UsdPhysics.PrismaticJoint):
        key = "linear_position"
    else:
        return False
    with warnings.catch_warnings():
        # parse_joint already warned about any non-schema attribute read here.
        warnings.simplefilter("ignore", NewtonWarning)
        return R.get_value_with_resolver(joint_prim, PrimType.JOINT, key, default=None, verbose=False)[1] is not None


def _equivalent_angle_within_limits(angle: float, lower: float, upper: float, tolerance: float = 1.0e-5) -> float:
    """Return ``angle`` shifted by a multiple of 2*pi into ``[lower, upper]``, or ``angle`` if none fits.

    Of the equivalent angles inside the limits, the one closest to ``angle`` is returned. An
    equivalent angle within ``tolerance`` of a limit, as left by float32 rounding of a pose
    authored at that limit, counts as inside and is clamped to the limit.
    """
    two_pi = 2.0 * math.pi
    if lower <= angle <= upper:
        return angle
    candidates = []
    if math.isfinite(lower):
        candidates.append(angle + two_pi * math.ceil((lower - tolerance - angle) / two_pi))
    if math.isfinite(upper):
        candidates.append(angle + two_pi * math.floor((upper + tolerance - angle) / two_pi))
    inside = [c for c in candidates if lower - tolerance <= c <= upper + tolerance]
    if not inside:
        return angle
    return min(max(min(inside, key=lambda c: abs(c - angle)), lower), upper)


def unwind_world_joint_coordinate(
    builder: ModelBuilder,
    joint: int,
    authored_anchor: wp.transform,
    has_initial_position: bool,
    tolerance: float = 1.0e-5,
) -> None:
    """Take a world joint's coordinate back out of a parent frame anchored at the child's authored pose.

    For a joint to the world, the importer anchors the parent frame at the child body's
    authored pose, because authoring tools often write the world-side local pose
    relative to an ancestor Xform. That anchor already contains the joint coordinate
    the body is authored at, so the coordinate would otherwise become the joint's zero,
    or be applied a second time when an initial position is also authored.

    For a revolute or prismatic joint whose authored world-side frame ``authored_anchor``
    differs from the anchor only by a motion along the joint axis, which is the case when
    the world-side local pose is authored in world coordinates, that motion is the
    coordinate the body is authored at. It is removed from the parent frame, so the
    authored frame stays the joint's zero. An authored initial position, which
    ``builder.joint_q`` already holds, is kept as it is, even where it differs from the
    body pose. Otherwise the coordinate is stored as the joint's initial position, so the
    body keeps its authored pose. Other joints, and anchors that differ from the authored
    frame in any other way, are left as they are.

    Args:
        builder: The builder holding the joint.
        joint: Index of the joint whose parent frame was anchored at its child.
        authored_anchor: World-side joint frame as authored, in the same frame as
            ``builder.joint_X_p[joint]``.
        has_initial_position: Whether the joint has an authored initial position,
            which ``builder.joint_q`` already holds.
        tolerance: Tolerance, in radians and meters, for treating the difference
            between the two frames as a motion along the joint axis.
    """
    kind = builder.joint_type[joint]
    if kind not in (JointType.REVOLUTE, JointType.PRISMATIC):
        return
    anchor = wp.transform(*builder.joint_X_p[joint])
    q_index = builder.joint_q_start[joint]
    axis = wp.normalize(wp.vec3(*builder.joint_axis[builder.joint_qd_start[joint]]))

    # Joint coordinate that takes the authored frame to the anchor, if it is a motion along the axis
    delta = wp.transform_inverse(wp.transform(*authored_anchor)) * anchor
    offset = np.array(wp.transform_get_translation(delta), dtype=float)
    rotation_axis, rotation_angle = wp.quat_to_axis_angle(wp.transform_get_rotation(delta))
    rotation = np.array(rotation_axis, dtype=float) * float(rotation_angle)
    axis_np = np.array(axis, dtype=float)
    if kind == JointType.REVOLUTE:
        off_axis = rotation - np.dot(rotation, axis_np) * axis_np
        if np.linalg.norm(offset) > tolerance or np.linalg.norm(off_axis) > tolerance:
            return
        coordinate = float(np.dot(rotation, axis_np))
        # quat_to_axis_angle can return angles above pi: start from the equivalent angle in (-pi, pi]
        coordinate = math.atan2(math.sin(coordinate), math.cos(coordinate))
        dof = builder.joint_qd_start[joint]
        coordinate = _equivalent_angle_within_limits(
            coordinate, builder.joint_limit_lower[dof], builder.joint_limit_upper[dof]
        )
    else:
        off_axis = offset - np.dot(offset, axis_np) * axis_np
        if np.linalg.norm(rotation) > tolerance or np.linalg.norm(off_axis) > tolerance:
            return
        coordinate = float(np.dot(offset, axis_np))
    if not has_initial_position:
        builder.joint_q[q_index] = coordinate

    if coordinate == 0.0:
        return
    if kind == JointType.REVOLUTE:
        motion = wp.transform(wp.vec3(0.0), wp.quat_from_axis_angle(axis, coordinate))
    else:
        motion = wp.transform(axis * coordinate, wp.quat_identity())
    builder.joint_X_p[joint] = anchor * wp.transform_inverse(motion)


def resolve_joint_parent_child(
    joint_desc: UsdPhysics.JointDesc,
    body_index_map: dict[str, int],
    get_transforms: bool = True,
    *,
    verbose: bool,
):
    """Resolve the parent and child of a joint and return their parent + child transforms if requested."""
    if get_transforms:
        parent_tf = wp.transform(joint_desc.localPose0Position, usd.value_to_warp(joint_desc.localPose0Orientation))
        child_tf = wp.transform(joint_desc.localPose1Position, usd.value_to_warp(joint_desc.localPose1Orientation))
    else:
        parent_tf = None
        child_tf = None

    parent_path = str(joint_desc.body0)
    child_path = str(joint_desc.body1)
    parent_id = body_index_map.get(parent_path, -1)
    child_id = body_index_map.get(child_path, -1)
    if _endpoints_swapped(joint_desc, body_index_map):
        if parent_id == -1:
            raise ValueError(f"Unable to parse joint {joint_desc.primPath}: both bodies unresolved")
        parent_id, child_id = child_id, parent_id
        if get_transforms:
            parent_tf, child_tf = child_tf, parent_tf
        if verbose:
            logger.info("Joint %s connects %s to world", joint_desc.primPath, parent_path)
    if get_transforms:
        return parent_id, child_id, parent_tf, child_tf
    else:
        return parent_id, child_id


def _collision_enabled_authored(joint_prim: Usd.Prim) -> bool:
    """Whether the joint prim authors ``physics:collisionEnabled`` at the default time (an explicit choice)."""
    from pxr import Usd

    attr = joint_prim.GetAttribute("physics:collisionEnabled")
    # Time samples alone resolve to the fallback at the default time, which the parsed joint reads.
    return bool(attr) and attr.GetResolveInfo(Usd.TimeCode.Default()).GetSource() == Usd.ResolveInfoSourceDefault


def _joint_filters_parent(
    joint_prim: Usd.Prim, joint_desc: UsdPhysics.JointDesc, is_fixed: bool, scene_filter_parent: bool
) -> bool:
    """Resolve ``collision_filter_parent`` for a joint prim.

    An authored ``physics:collisionEnabled`` wins. Otherwise the PhysicsScene's ``mjc:flag:filterparent``
    applies to non-fixed joints; fixed joints keep the filter because MuJoCo welds those bodies.
    """
    if _collision_enabled_authored(joint_prim):
        return not joint_desc.collisionEnabled
    return scene_filter_parent or is_fixed


def _can_reverse_joint_axes(
    linear_axes: list[ModelBuilder.JointDofConfig],
    angular_axes: list[ModelBuilder.JointDofConfig],
) -> bool:
    """Return whether negating the DOF axes reverses a joint whose endpoints were swapped.

    UsdPhysics measures a joint coordinate from the body0 frame to the body1 frame, so
    swapping the endpoints inverts the joint motion. Negating every axis inverts it exactly
    only when the DOF motions commute: translations alone, or one rotation with
    translations along its axis.

    Args:
        linear_axes: The translational DOFs.
        angular_axes: The rotational DOFs.

    Returns:
        ``True`` if negating the axes reverses the joint exactly.
    """
    if not angular_axes:
        return True
    rotation_axis = np.array(angular_axes[0].axis)
    return len(angular_axes) == 1 and all(
        np.linalg.norm(np.cross(np.array(dof.axis), rotation_axis)) < 1e-6 for dof in linear_axes
    )


def _warn_irreversible_joint(description: str) -> None:
    """Warn that a swapped joint keeps its authored axes because Newton cannot reverse it.

    Args:
        description: The joint prim path, or the merged joint prim paths.
    """
    warnings.warn(
        f"Newton cannot reverse {description}, so it keeps the authored axes. Newton reverses a joint whose "
        "physics:body1 is not an imported rigid body, but it can only reverse a joint with no rotational axis, "
        "or one rotational axis with every translational axis parallel to it. Any limits, drives, or initial "
        "state of this joint may act in the mirrored direction. To avoid this, author the joint with the rigid "
        "body as physics:body1.",
        NewtonWarning,
        stacklevel=_external_warning_stacklevel(),
    )


def parse_joint(
    joint_desc: UsdPhysics.JointDesc,
    incoming_xform: wp.transform | None = None,
    *,
    builder: ModelBuilder,
    stage: Usd.Stage,
    R: SchemaResolverManager,
    joint_properties: _UsdJointProperties,
    path_body_map: dict[str, int],
    path_joint_map: dict[str, int],
    builder_custom_attr_joint: list[ModelBuilder.CustomAttribute],
    physics_scene_prim: Usd.Prim | None,
    usd_axis_to_axis: dict[UsdPhysics.Axis, Axis],
    DegreesToRadian: float,
    default_joint_armature: float,
    default_joint_friction: float,
    default_joint_limit_ke: float,
    default_joint_limit_kd: float,
    default_joint_velocity_limit: float,
    joint_drive_gains_scaling: float,
    force_position_velocity_actuation: bool,
    only_load_enabled_joints: bool,
    collect_schema_attrs: bool,
    verbose: bool,
    solreflimit_mode_key: str,
    solreflimit_gain_baseline_key: str,
    _should_write_solreflimit_mode: Callable[[], bool],
    _should_write_solreflimit_gain_baseline: Callable[[], bool],
    resolve_joint_parent_child: Callable[..., Any],
    scene_filter_parent: bool = True,
    articulation_root: bool = False,
) -> int | None:
    """Parse a joint description and add it to the builder. Returns the resulting joint index if successful, None otherwise.

    ``scene_filter_parent`` is the PhysicsScene's ``mjc:flag:filterparent`` value; it decides
    ``collision_filter_parent`` for non-fixed joints that do not author ``physics:collisionEnabled``.
    """
    from pxr import UsdPhysics

    if not joint_desc.jointEnabled and only_load_enabled_joints:
        return None
    key = joint_desc.type
    joint_path = str(joint_desc.primPath)
    joint_prim = stage.GetPrimAtPath(joint_desc.primPath)
    # collect engine-specific attributes on the joint prim if requested
    if collect_schema_attrs:
        R.collect_prim_attrs(joint_prim)
    parent_id, child_id, parent_tf, child_tf = resolve_joint_parent_child(  # pyright: ignore[reportAssignmentType]
        joint_desc, path_body_map, get_transforms=True
    )
    # A swap reverses the direction of the authored joint coordinate. Negating the joint
    # axes restores it, so authored limits, targets, and state keep their meaning.
    endpoints_swapped = _endpoints_swapped(joint_desc, path_body_map)

    if incoming_xform is not None:
        parent_tf = incoming_xform * parent_tf

    # Extract custom attributes for this joint
    joint_custom_attrs = usd.get_custom_attribute_values(
        joint_prim,
        builder_custom_attr_joint,
        context={
            "builder": builder,
            "physics_scene_prim": physics_scene_prim,
        },
    )
    joint_params = {
        "parent": parent_id,
        "child": child_id,
        "parent_xform": parent_tf,
        "child_xform": child_tf,
        "label": joint_path,
        "collision_filter_parent": parent_id != -1
        and _joint_filters_parent(joint_prim, joint_desc, key == UsdPhysics.ObjectType.FixedJoint, scene_filter_parent),
        "enabled": joint_desc.jointEnabled,
        "custom_attributes": joint_custom_attrs,
    }

    joint_index: int | None = None
    if key == UsdPhysics.ObjectType.FixedJoint:
        joint_index = builder.add_joint_fixed(**joint_params)
    elif key == UsdPhysics.ObjectType.RevoluteJoint or key == UsdPhysics.ObjectType.PrismaticJoint:
        is_revolute = key == UsdPhysics.ObjectType.RevoluteJoint
        dof = joint_properties.resolve_dof_params(
            joint_prim,
            joint_desc,
            is_revolute,
            joint_drive_gains_scaling=joint_drive_gains_scaling,
            force_position_velocity_actuation=force_position_velocity_actuation,
        )
        stiffness, rest_q, ref = _resolve_scalar_spring(
            joint_prim, is_revolute, builder, joint_properties, physics_scene_prim, joint_custom_attrs
        )
        _shift_joint_limits_for_reference(dof, {"mujoco:dof_ref": ref})
        joint_params["stiffness"] = stiffness
        joint_params["rest_q"] = rest_q
        if _should_write_solreflimit_mode():
            joint_custom_attrs[solreflimit_mode_key] = dof.limit_solref_mode
        if _should_write_solreflimit_gain_baseline():
            joint_custom_attrs[solreflimit_gain_baseline_key] = wp.vec2(dof.limit_ke, dof.limit_kd)
        axis = usd_axis_to_axis[joint_desc.axis]
        joint_params["axis"] = -axis.to_vec3() if endpoints_swapped else axis
        joint_params["limit_lower"] = dof.limit_lower
        joint_params["limit_upper"] = dof.limit_upper
        joint_params["limit_ke"] = dof.limit_ke
        joint_params["limit_kd"] = dof.limit_kd
        joint_params["armature"] = dof.armature
        joint_params["friction"] = dof.friction
        joint_params["damping"] = dof.damping
        joint_params["velocity_limit"] = dof.velocity_limit
        joint_params["effort_limit"] = dof.effort_limit
        if dof.has_drive:
            joint_params["target_qd"] = dof.target_vel
            joint_params["target_q"] = dof.target_pos
            joint_params["target_ke"] = dof.target_ke
            joint_params["target_kd"] = dof.target_kd
        joint_params["actuator_mode"] = dof.actuator_mode

        # Initial joint state, applied after creation (already in Newton units)
        initial_position = dof.initial_position
        initial_velocity = dof.initial_velocity

        if is_revolute:
            joint_index = builder.add_joint_revolute(**joint_params)
        else:
            joint_index = builder.add_joint_prismatic(**joint_params)
    elif key == UsdPhysics.ObjectType.SphericalJoint:
        joint_params["armature"] = R.get_value(
            joint_prim, prim_type=PrimType.JOINT, key="armature", default=default_joint_armature, verbose=verbose
        )
        joint_params["friction"] = R.get_value(
            joint_prim, prim_type=PrimType.JOINT, key="friction", default=default_joint_friction, verbose=verbose
        )
        _, joint_damping = joint_properties.resolve_joint_damping(joint_prim)
        joint_params["stiffness"] = R.get_value(
            joint_prim,
            PrimType.JOINT,
            "stiffness",
            default=joint_custom_attrs.pop("mujoco:dof_passive_stiffness", builder.default_joint_cfg.stiffness),
        )
        joint_custom_attrs.pop("mujoco:dof_springref", None)
        joint_params["damping"] = joint_damping
        joint_index = builder.add_joint_ball(**joint_params)
    elif key == UsdPhysics.ObjectType.D6Joint:
        unsupported_ref_keys = ("mujoco:dof_ref", "mujoco:dof_springref")
        unsupported_ref_attrs = [key for key in unsupported_ref_keys if key in joint_custom_attrs]
        if unsupported_ref_attrs:
            usd_attrs = ", ".join(
                "mjc:ref" if key == "mujoco:dof_ref" else "mjc:springref" for key in unsupported_ref_attrs
            )
            warnings.warn(
                f"Ignoring {usd_attrs} on native D6 joint {joint_path}: "
                "MuJoCo has no D6 joint or corresponding reference-coordinate semantics.",
                NewtonWarning,
                stacklevel=2,
            )
            for attr_key in unsupported_ref_attrs:
                del joint_custom_attrs[attr_key]
        joint_stiffness = R.get_value(
            joint_prim,
            PrimType.JOINT,
            "stiffness",
            default=joint_custom_attrs.pop("mujoco:dof_passive_stiffness", builder.default_joint_cfg.stiffness),
        )
        joint_armature = R.get_value(
            joint_prim, prim_type=PrimType.JOINT, key="armature", default=default_joint_armature, verbose=verbose
        )
        joint_friction = R.get_value(
            joint_prim, prim_type=PrimType.JOINT, key="friction", default=default_joint_friction, verbose=verbose
        )
        joint_linear_damping, joint_angular_damping = joint_properties.resolve_joint_damping(joint_prim)
        joint_velocity_limit = R.get_value(
            joint_prim, prim_type=PrimType.JOINT, key="velocity_limit", default=None, verbose=verbose
        )
        # NewtonJointAPI uses +inf for "unlimited"; treat it as the builder default below.
        if joint_velocity_limit == float("inf"):
            joint_velocity_limit = None
        limit_ke = R.get_value(joint_prim, prim_type=PrimType.JOINT, key="limit_ke", default=None, verbose=verbose)
        limit_kd = R.get_value(joint_prim, prim_type=PrimType.JOINT, key="limit_kd", default=None, verbose=verbose)
        linear_axes = []
        angular_axes = []
        d6_initial_positions = {}
        d6_initial_velocities = {}
        d6_dof_axes = []
        linear_solref_modes: list[int] = []
        angular_solref_modes: list[int] = []

        trans_axes = {
            UsdPhysics.JointDOF.TransX: ("transX", (1.0, 0.0, 0.0)),
            UsdPhysics.JointDOF.TransY: ("transY", (0.0, 1.0, 0.0)),
            UsdPhysics.JointDOF.TransZ: ("transZ", (0.0, 0.0, 1.0)),
        }
        rot_axes = {
            UsdPhysics.JointDOF.RotX: ("rotX", (1.0, 0.0, 0.0)),
            UsdPhysics.JointDOF.RotY: ("rotY", (0.0, 1.0, 0.0)),
            UsdPhysics.JointDOF.RotZ: ("rotZ", (0.0, 0.0, 1.0)),
        }
        limits = {limit.first: limit.second for limit in joint_desc.jointLimits}
        # A bare D6 used as a fixed articulation root anchors the base to the world.
        fixed_root = articulation_root and parent_id == -1 and not limits and not joint_desc.jointDrives
        axes = {} if fixed_root else trans_axes | rot_axes
        for dof, (axis_name, axis) in axes.items():
            limit = limits.get(dof)
            if limit is not None and limit.enabled:
                scale = DegreesToRadian if dof in rot_axes else 1.0
                limit_lower = limit.lower * scale
                limit_upper = limit.upper * scale
            else:
                limit_lower = builder.default_joint_cfg.limit_lower
                limit_upper = builder.default_joint_cfg.limit_upper

            if not limit_lower < limit_upper:
                continue

            def define_joint_targets(dof, joint_desc):
                target_pos = (
                    0.0  # TODO: parse target from state:*:physics:appliedForce usd attribute when no drive is present
                )
                target_vel = 0.0
                target_ke = 0.0
                target_kd = 0.0
                effort_limit = MAXVAL
                has_drive = False
                for drive in joint_desc.jointDrives:
                    if drive.first != dof:
                        continue
                    if drive.second.enabled:
                        has_drive = True
                        target_vel = drive.second.targetVelocity
                        target_pos = drive.second.targetPosition
                        target_ke = drive.second.stiffness
                        target_kd = drive.second.damping
                        # UsdPhysics uses +inf maxForce for "unlimited"; Newton uses the finite MAXVAL.
                        effort_limit = drive.second.forceLimit if drive.second.forceLimit != float("inf") else MAXVAL
                actuator_mode = JointTargetMode.from_gains(
                    target_ke, target_kd, force_position_velocity_actuation, has_drive=has_drive
                )
                return target_pos, target_vel, target_ke, target_kd, effort_limit, actuator_mode

            target_pos, target_vel, target_ke, target_kd, effort_limit, actuator_mode = define_joint_targets(
                dof, joint_desc
            )

            d6_initial_positions[axis_name] = R.get_value(
                joint_prim, PrimType.JOINT, f"{axis_name}_position", default=None, verbose=verbose
            )
            d6_initial_velocities[axis_name] = R.get_value(
                joint_prim, PrimType.JOINT, f"{axis_name}_velocity", default=None, verbose=verbose
            )
            d6_dof_axes.append(axis_name)
            if dof in trans_axes:
                fallback_limit_ke, limit_ke_source = joint_properties.resolve_joint_limit_gain(
                    joint_prim,
                    f"limit_{axis_name}_ke",
                    default_joint_limit_ke,
                )
                fallback_limit_kd, limit_kd_source = joint_properties.resolve_joint_limit_gain(
                    joint_prim,
                    f"limit_{axis_name}_kd",
                    default_joint_limit_kd,
                )
                current_joint_limit_ke, limit_ke_source = _resolve_newton_limit_ke(
                    limit_ke, fallback_limit_ke, limit_ke_source, default_joint_limit_ke
                )
                current_joint_limit_kd, limit_kd_source = _resolve_newton_limit_kd(
                    limit_ke, limit_kd, fallback_limit_kd, limit_kd_source, default_joint_limit_kd
                )
                linear_axes.append(
                    ModelBuilder.JointDofConfig(
                        axis=axis,
                        limit_lower=limit_lower,
                        limit_upper=limit_upper,
                        limit_ke=current_joint_limit_ke,
                        limit_kd=current_joint_limit_kd,
                        target_q=target_pos,
                        target_qd=target_vel,
                        target_ke=target_ke,
                        target_kd=target_kd,
                        damping=joint_linear_damping,
                        stiffness=joint_stiffness,
                        armature=joint_armature,
                        effort_limit=effort_limit,
                        velocity_limit=joint_velocity_limit
                        if joint_velocity_limit is not None
                        else default_joint_velocity_limit,
                        friction=joint_friction,
                        actuator_mode=actuator_mode,
                    )
                )
                linear_solref_modes.append(
                    joint_properties.joint_limit_solref_mode(joint_prim, limit_ke_source, limit_kd_source)
                )
            else:
                fallback_limit_ke, limit_ke_source = joint_properties.resolve_joint_limit_gain(
                    joint_prim,
                    f"limit_{axis_name}_ke",
                    default_joint_limit_ke * DegreesToRadian,
                )
                fallback_limit_kd, limit_kd_source = joint_properties.resolve_joint_limit_gain(
                    joint_prim,
                    f"limit_{axis_name}_kd",
                    default_joint_limit_kd * DegreesToRadian,
                )
                current_joint_limit_ke, limit_ke_source = _resolve_newton_limit_ke(
                    limit_ke,
                    fallback_limit_ke,
                    limit_ke_source,
                    default_joint_limit_ke * DegreesToRadian,
                )
                current_joint_limit_kd, limit_kd_source = _resolve_newton_limit_kd(
                    limit_ke,
                    limit_kd,
                    fallback_limit_kd,
                    limit_kd_source,
                    default_joint_limit_kd * DegreesToRadian,
                )

                angular_axes.append(
                    ModelBuilder.JointDofConfig(
                        axis=axis,
                        limit_lower=limit_lower,
                        limit_upper=limit_upper,
                        limit_ke=current_joint_limit_ke / DegreesToRadian,
                        limit_kd=current_joint_limit_kd / DegreesToRadian,
                        target_q=target_pos * DegreesToRadian,
                        target_qd=target_vel * DegreesToRadian,
                        target_ke=target_ke / DegreesToRadian / joint_drive_gains_scaling,
                        target_kd=target_kd / DegreesToRadian / joint_drive_gains_scaling,
                        damping=joint_angular_damping,
                        stiffness=joint_stiffness,
                        armature=joint_armature,
                        effort_limit=effort_limit,
                        velocity_limit=joint_velocity_limit * DegreesToRadian
                        if joint_velocity_limit is not None
                        else default_joint_velocity_limit,
                        friction=joint_friction,
                        actuator_mode=actuator_mode,
                    )
                )
                angular_solref_modes.append(
                    joint_properties.joint_limit_solref_mode(joint_prim, limit_ke_source, limit_kd_source)
                )

        if _should_write_solreflimit_mode():
            joint_custom_attrs[solreflimit_mode_key] = linear_solref_modes + angular_solref_modes
        if _should_write_solreflimit_gain_baseline():
            joint_custom_attrs[solreflimit_gain_baseline_key] = [
                wp.vec2(axis.limit_ke, axis.limit_kd) for axis in [*linear_axes, *angular_axes]
            ]

        # Without any free axis the joint is a weld in MuJoCo: it keeps the parent filter unless the
        # joint authors physics:collisionEnabled.
        joint_params["collision_filter_parent"] = parent_id != -1 and _joint_filters_parent(
            joint_prim, joint_desc, not linear_axes and not angular_axes, scene_filter_parent
        )
        if endpoints_swapped:
            if _can_reverse_joint_axes(linear_axes, angular_axes):
                for axis in [*linear_axes, *angular_axes]:
                    axis.axis = -axis.axis
            else:
                _warn_irreversible_joint(f"joint {joint_path}")

        if "mujoco:joint_dof_label" in builder.custom_attributes:
            joint_custom_attrs["mujoco:joint_dof_label"] = [f"{joint_path}:{axis}" for axis in d6_dof_axes]
        joint_index = builder.add_joint_d6(**joint_params, linear_axes=linear_axes, angular_axes=angular_axes)
    elif key == UsdPhysics.ObjectType.DistanceJoint:
        joint_index = builder.add_joint_distance(
            **joint_params,
            min_distance=joint_desc.limit.lower if joint_desc.minEnabled else -1.0,
            max_distance=joint_desc.limit.upper if joint_desc.maxEnabled else -1.0,
        )
    else:
        raise NotImplementedError(f"Unsupported joint type {key}")

    if joint_index is None:
        raise ValueError(f"Failed to add joint {joint_path}")

    # map the joint path to the index at insertion time
    path_joint_map[joint_path] = joint_index

    # Apply saved initial joint state after joint creation
    if key in (UsdPhysics.ObjectType.RevoluteJoint, UsdPhysics.ObjectType.PrismaticJoint):
        joint_type_str = "revolute" if key == UsdPhysics.ObjectType.RevoluteJoint else "prismatic"
        if initial_position is not None:
            builder.joint_q[builder.joint_q_start[joint_index]] = initial_position
            if verbose:
                unit = "rad" if key == UsdPhysics.ObjectType.RevoluteJoint else "m"
                logger.info("Set %s joint %s position to %s (%s)", joint_type_str, joint_index, initial_position, unit)
        if initial_velocity is not None:
            builder.joint_qd[builder.joint_qd_start[joint_index]] = initial_velocity
            if verbose:
                unit = "rad/s" if key == UsdPhysics.ObjectType.RevoluteJoint else "m/s"
                logger.info("Set %s joint %s velocity to %s %s", joint_type_str, joint_index, initial_velocity, unit)
    elif key == UsdPhysics.ObjectType.D6Joint:
        # Apply D6 joint initial state
        q_start = builder.joint_q_start[joint_index]
        qd_start = builder.joint_qd_start[joint_index]

        # Get joint coordinate and DOF ranges
        if joint_index + 1 < len(builder.joint_q_start):
            q_end = builder.joint_q_start[joint_index + 1]
            qd_end = builder.joint_qd_start[joint_index + 1]
        else:
            q_end = len(builder.joint_q)
            qd_end = len(builder.joint_qd)

        # Apply initial values for each axis that was actually added as a DOF
        for dof_idx, axis_name in enumerate(d6_dof_axes):
            if dof_idx >= (qd_end - qd_start):
                break

            is_rot = axis_name.startswith("rot")
            pos = d6_initial_positions.get(axis_name)
            vel = d6_initial_velocities.get(axis_name)

            if pos is not None and q_start + dof_idx < q_end:
                coord_val = pos * DegreesToRadian if is_rot else pos
                builder.joint_q[q_start + dof_idx] = coord_val
                if verbose:
                    logger.info(
                        "Set D6 joint %s %s position to %s (%s)", joint_index, axis_name, pos, "deg" if is_rot else "m"
                    )

            if vel is not None and qd_start + dof_idx < qd_end:
                vel_val = vel * DegreesToRadian if is_rot else vel
                builder.joint_qd[qd_start + dof_idx] = vel_val
                if verbose:
                    logger.info(
                        "Set D6 joint %s %s velocity to %s (%s)",
                        joint_index,
                        axis_name,
                        vel,
                        "deg/s" if is_rot else "m/s",
                    )

    return joint_index


def parse_merged_joints(
    joint_paths: list[str],
    incoming_xform: wp.transform | None = None,
    *,
    builder: ModelBuilder,
    stage: Usd.Stage,
    R: SchemaResolverManager,
    joint_properties: _UsdJointProperties,
    joint_descriptions: dict[str, UsdPhysics.JointDesc],
    path_body_map: dict[str, int],
    path_joint_map: dict[str, int],
    merged_dof_offset: dict[str, int],
    builder_custom_attr_joint: list[ModelBuilder.CustomAttribute],
    physics_scene_prim: Usd.Prim | None,
    usd_axis_to_axis: dict[UsdPhysics.Axis, Axis],
    default_joint_velocity_limit: float,
    joint_drive_gains_scaling: float,
    force_position_velocity_actuation: bool,
    only_load_enabled_joints: bool,
    collect_schema_attrs: bool,
    verbose: bool,
    solreflimit_mode_key: str,
    solreflimit_gain_baseline_key: str,
    _should_write_solreflimit_mode: Callable[[], bool],
    _should_write_solreflimit_gain_baseline: Callable[[], bool],
    resolve_joint_parent_child: Callable[..., Any],
    scene_filter_parent: bool = True,
) -> int | None:
    """Combine multiple single-DOF joints between the same two bodies into one D6 joint.

    This handles USD files where multi-DOF MuJoCo joints are represented as
    separate PhysicsRevoluteJoint / PhysicsPrismaticJoint prims connecting the
    same parent and child bodies.  The individual joints are merged into a
    single :func:`~newton.ModelBuilder.add_joint_d6` call, following the same
    pattern used by the MJCF importer.

    Args:
        joint_paths: Prim paths of the joints to merge (all must share the
            same body pair).
        incoming_xform: Optional world-space transform applied to the parent
            frame of the first joint.

    Returns:
        The builder joint index of the newly created D6 joint, or ``None`` if
        all joints in the group are disabled.
    """
    from pxr import UsdPhysics

    linear_axes: list[ModelBuilder.JointDofConfig] = []
    angular_axes: list[ModelBuilder.JointDofConfig] = []
    # Track prim paths and initial state separately for linear/angular DOFs
    # because add_joint_d6 orders linear DOFs first, then angular
    linear_prim_paths: list[str] = []
    angular_prim_paths: list[str] = []
    linear_initial_pos: list[float | None] = []
    linear_initial_vel: list[float | None] = []
    angular_initial_pos: list[float | None] = []
    angular_initial_vel: list[float | None] = []
    enabled_count = 0
    sibling_descs = []
    swapped_axes: list[ModelBuilder.JointDofConfig] = []

    # Find the first enabled joint to use as representative for transforms and metadata
    first_desc = None
    first_prim = None
    for jp in joint_paths:
        jd = joint_descriptions[jp]
        if not jd.jointEnabled and only_load_enabled_joints:
            continue
        first_desc = jd
        first_prim = stage.GetPrimAtPath(jd.primPath)
        break
    if first_desc is None:
        return None  # all joints disabled

    parent_id, child_id, parent_tf, child_tf = resolve_joint_parent_child(  # pyright: ignore[reportAssignmentType]
        first_desc, path_body_map, get_transforms=True
    )
    if incoming_xform is not None:
        parent_tf = incoming_xform * parent_tf

    # Warn if any sibling joint has a different anchor position.
    # Different local rotations are expected (they encode different DOF axis directions)
    # and are handled by remapping axes into the representative frame.
    for jp in joint_paths:
        jd = joint_descriptions[jp]
        if jd is first_desc:
            continue
        _, _, other_parent_tf, other_child_tf = resolve_joint_parent_child(  # pyright: ignore[reportAssignmentType]
            jd, path_body_map, get_transforms=True
        )
        parent_pos_match = np.allclose(parent_tf.p, other_parent_tf.p, atol=1e-6)
        child_pos_match = np.allclose(child_tf.p, other_child_tf.p, atol=1e-6)
        if not (parent_pos_match and child_pos_match):
            warnings.warn(
                f"Merged joint {jp} has different anchor positions than representative "
                f"{first_desc.primPath}; using representative positions for the D6 joint.",
                NewtonWarning,
                stacklevel=2,
            )
            break

    # Split custom attributes into joint-level (one value per joint) and
    # per-DOF (one value per DOF).  Joint-level attrs come from the
    # representative prim; per-DOF attrs are collected from each sibling.
    joint_freq_attrs = [a for a in builder_custom_attr_joint if a.frequency == AttributeFrequency.JOINT]
    dof_freq_attrs = [
        a
        for a in builder_custom_attr_joint
        if a.frequency in (AttributeFrequency.JOINT_DOF, AttributeFrequency.JOINT_COORD)
    ]
    joint_custom_attrs = usd.get_custom_attribute_values(
        first_prim,
        joint_freq_attrs,
        context={
            "builder": builder,
            "physics_scene_prim": physics_scene_prim,
        },
    )
    # Per-DOF custom attributes accumulated separately for linear / angular
    # so we can reorder to D6 DOF order (linear first, then angular).
    linear_dof_custom: list[dict[str, Any]] = []
    angular_dof_custom: list[dict[str, Any]] = []

    # Cache the representative parent-side rotation for axis remapping
    rep_parent_rot = np.array(parent_tf.q, dtype=float)

    for jp in joint_paths:
        jd = joint_descriptions[jp]
        if not jd.jointEnabled and only_load_enabled_joints:
            continue
        jp_prim = stage.GetPrimAtPath(jd.primPath)
        sibling_descs.append((jp_prim, jd))
        if collect_schema_attrs:
            R.collect_prim_attrs(jp_prim)

        key = jd.type
        if key not in (UsdPhysics.ObjectType.RevoluteJoint, UsdPhysics.ObjectType.PrismaticJoint):
            raise ValueError(
                f"Cannot merge joint {jp} of type {key} into a D6 joint. "
                "Only RevoluteJoint and PrismaticJoint are supported for merging."
            )

        is_revolute = key == UsdPhysics.ObjectType.RevoluteJoint
        dof = joint_properties.resolve_dof_params(
            jp_prim,
            jd,
            is_revolute,
            joint_drive_gains_scaling=joint_drive_gains_scaling,
            force_position_velocity_actuation=force_position_velocity_actuation,
        )
        initial_position = dof.initial_position
        initial_velocity = dof.initial_velocity

        # Collect per-DOF custom attributes before constructing the D6
        # axis so MuJoCo reference offsets can be applied to its limits.
        sibling_dof_attrs = usd.get_custom_attribute_values(
            jp_prim,
            dof_freq_attrs,
            context={
                "builder": builder,
                "physics_scene_prim": physics_scene_prim,
            },
        )
        stiffness, rest_q, ref = _resolve_scalar_spring(
            jp_prim, is_revolute, builder, joint_properties, physics_scene_prim, sibling_dof_attrs
        )
        _shift_joint_limits_for_reference(dof, {"mujoco:dof_ref": ref})
        if _should_write_solreflimit_mode():
            sibling_dof_attrs[solreflimit_mode_key] = dof.limit_solref_mode
        if _should_write_solreflimit_gain_baseline():
            sibling_dof_attrs[solreflimit_gain_baseline_key] = wp.vec2(dof.limit_ke, dof.limit_kd)

        # Compute the DOF axis in the representative joint's frame.
        # Each USD joint may have a different localRot that orients its fixed axis
        # (X, Y, or Z) to the physical DOF direction.  We remap into the rep frame.
        _, _, jp_parent_tf, _ = resolve_joint_parent_child(  # pyright: ignore[reportAssignmentType]
            jd, path_body_map, get_transforms=True
        )
        jp_parent_rot = np.array(jp_parent_tf.q, dtype=float)
        # q and -q represent the same rotation
        if abs(np.dot(rep_parent_rot, jp_parent_rot)) > 1.0 - 1e-6:
            # Same rotation — use the original axis directly
            dof_axis = usd_axis_to_axis[jd.axis]
        else:
            # Different rotation — transform axis into rep frame
            rep_q_inv = wp.quat_inverse(wp.quat(*rep_parent_rot.tolist()))
            jp_q = wp.quat(*jp_parent_rot.tolist())
            relative_q = wp.mul(rep_q_inv, jp_q)
            # Axis enum value: 0=X, 1=Y, 2=Z → unit vector
            axis_idx = int(usd_axis_to_axis[jd.axis])
            axis_unit = [0.0, 0.0, 0.0]
            axis_unit[axis_idx] = 1.0
            rotated = wp.quat_rotate(relative_q, wp.vec3(axis_unit[0], axis_unit[1], axis_unit[2]))
            dof_axis = (float(rotated[0]), float(rotated[1]), float(rotated[2]))

        ax = ModelBuilder.JointDofConfig(
            axis=dof_axis,
            limit_lower=dof.limit_lower,
            limit_upper=dof.limit_upper,
            limit_ke=dof.limit_ke,
            limit_kd=dof.limit_kd,
            target_q=dof.target_pos,
            target_qd=dof.target_vel,
            target_ke=dof.target_ke,
            target_kd=dof.target_kd,
            damping=dof.damping,
            stiffness=stiffness,
            rest_q=rest_q,
            armature=dof.armature,
            friction=dof.friction,
            effort_limit=dof.effort_limit if dof.effort_limit is not None else MAXVAL,
            velocity_limit=dof.velocity_limit if dof.velocity_limit is not None else default_joint_velocity_limit,
            actuator_mode=dof.actuator_mode,
        )
        if _endpoints_swapped(jd, path_body_map):
            swapped_axes.append(ax)

        if is_revolute:
            angular_axes.append(ax)
            angular_prim_paths.append(jp)
            angular_initial_pos.append(initial_position)
            angular_initial_vel.append(initial_velocity)
            angular_dof_custom.append(sibling_dof_attrs)
        else:
            linear_axes.append(ax)
            linear_prim_paths.append(jp)
            linear_initial_pos.append(initial_position)
            linear_initial_vel.append(initial_velocity)
            linear_dof_custom.append(sibling_dof_attrs)

        enabled_count += 1

    if enabled_count == 0:
        return None
    # Negate the axes of the swapped joints, as in parse_joint.
    if swapped_axes:
        if _can_reverse_joint_axes(linear_axes, angular_axes):
            for ax in swapped_axes:
                ax.axis = -ax.axis
        else:
            _warn_irreversible_joint(f"merged joints {', '.join(joint_paths)}")

    # D6 DOF order: linear first, then angular
    dof_prim_paths = linear_prim_paths + angular_prim_paths
    dof_initial_pos = linear_initial_pos + angular_initial_pos
    dof_initial_vel = linear_initial_vel + angular_initial_vel
    ordered_dof_custom = linear_dof_custom + angular_dof_custom

    # Merge per-DOF custom attributes into DOF-indexed dicts for add_joint_d6.
    # Each entry in ordered_dof_custom is a dict of {attr_key: value} from one sibling prim.
    # We assemble {attr_key: {dof_index: value}} so _process_joint_custom_attributes
    # assigns each DOF its own value instead of broadcasting from the representative.
    for dof_idx, dof_attrs in enumerate(ordered_dof_custom):
        for attr_key, value in dof_attrs.items():
            if attr_key not in joint_custom_attrs:
                joint_custom_attrs[attr_key] = {}
            existing = joint_custom_attrs[attr_key]
            if not isinstance(existing, dict):
                # First per-DOF value for an attr that was already set as a scalar
                # from the representative — convert to a dict to allow per-DOF override.
                joint_custom_attrs[attr_key] = {dof_idx: value}
            else:
                existing[dof_idx] = value

    # Use the representative (first enabled) joint path as the D6 joint label
    label = str(first_desc.primPath)

    # Register original prim paths as DOF labels so MjcActuator targets resolve correctly
    if "mujoco:joint_dof_label" in builder.custom_attributes:
        joint_custom_attrs["mujoco:joint_dof_label"] = dof_prim_paths

    # The merged joint filters if any sibling does, each resolved against the scene flag. Without any
    # free axis it is a weld in MuJoCo and keeps the filter unless a sibling authors collisionEnabled.
    is_weld = not linear_axes and not angular_axes
    collision_filter_parent = any(
        _joint_filters_parent(prim, desc, is_weld, scene_filter_parent) for prim, desc in sibling_descs
    )
    joint_index = builder.add_joint_d6(
        parent=parent_id,
        child=child_id,
        linear_axes=linear_axes if linear_axes else None,
        angular_axes=angular_axes if angular_axes else None,
        parent_xform=parent_tf,
        child_xform=child_tf,
        label=label,
        collision_filter_parent=parent_id != -1 and collision_filter_parent,
        enabled=first_desc.jointEnabled,
        custom_attributes=joint_custom_attrs,
    )

    # Register all original joint prim paths in path_joint_map and track per-path DOF offsets
    for jp in joint_paths:
        path_joint_map[jp] = joint_index
    for dof_idx, dof_path in enumerate(dof_prim_paths):
        merged_dof_offset[dof_path] = dof_idx

    # Apply initial positions/velocities
    q_start = builder.joint_q_start[joint_index]
    qd_start = builder.joint_qd_start[joint_index]
    for dof_idx, (pos, vel) in enumerate(zip(dof_initial_pos, dof_initial_vel, strict=True)):
        if pos is not None:
            builder.joint_q[q_start + dof_idx] = pos
        if vel is not None:
            builder.joint_qd[qd_start + dof_idx] = vel

    if verbose:
        logger.info(
            "Merged %s joints into D6 joint %s: %s linear + %s angular DOFs",
            len(joint_paths),
            joint_index,
            len(linear_axes),
            len(angular_axes),
        )

    return joint_index
