# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Import authored USD articulations using the importer's body and joint helpers."""

from __future__ import annotations

import itertools
import logging
import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import warp as wp

from ..sim.articulation import compute_2d_rotational_dofs, compute_3d_rotational_dofs
from ..sim.enums import JointType
from . import utils as usd
from ._joint_plan import _ArticulationJointPlan
from .schema_resolver import PrimType

if TYPE_CHECKING:
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    from ..sim.builder import ModelBuilder
    from .schema_resolver import SchemaResolverManager

logger = logging.getLogger(__name__)


def _initial_joint_motion(builder: ModelBuilder, joint: int) -> wp.transform | None:
    """Match ``eval_joint_motion`` for a scalar or D6 joint's initial pose."""
    q_start = builder.joint_q_start[joint]
    axis_start = builder.joint_qd_start[joint]
    linear_count, angular_count = builder.joint_dof_dim[joint]
    # D6 FK uses at most three linear coordinates and no rotation when more
    # than three angular coordinates are present.
    fk_linear_count = min(linear_count, 3)
    fk_angular_count = angular_count if angular_count <= 3 else 0
    q = builder.joint_q
    if not (
        any(q[q_start + i] != 0.0 for i in range(fk_linear_count))
        or any(q[q_start + linear_count + i] != 0.0 for i in range(fk_angular_count))
    ):
        return None

    position = wp.vec3()
    for i in range(fk_linear_count):
        position += builder.joint_axis[axis_start + i] * q[q_start + i]
    q_start += linear_count
    axis_start += linear_count
    axes = builder.joint_axis
    if angular_count == 1:
        rotation = wp.quat_from_axis_angle(axes[axis_start], q[q_start])
    elif angular_count == 2:
        rotation, _ = compute_2d_rotational_dofs(
            axes[axis_start], axes[axis_start + 1], q[q_start], q[q_start + 1], 0.0, 0.0
        )
    elif angular_count == 3:
        rotation, _ = compute_3d_rotational_dofs(
            axes[axis_start],
            axes[axis_start + 1],
            axes[axis_start + 2],
            q[q_start],
            q[q_start + 1],
            q[q_start + 2],
            0.0,
            0.0,
            0.0,
        )
    else:
        rotation = wp.quat_identity()
    return wp.transform(position, rotation)


def _parse_articulations(
    builder: ModelBuilder,
    stage: Usd.Stage,
    articulation_entries: list[tuple[Sdf.Path, UsdPhysics.ArticulationDesc]],
    *,
    R: SchemaResolverManager,
    xform_cache: UsdGeom.XformCache,
    body_specs: dict[str, UsdPhysics.RigidBodyDesc],
    joint_descriptions: dict[str, UsdPhysics.JointDesc],
    ignored_body_paths: set[str],
    mjc_equality_connect_or_weld_paths: set[str],
    path_body_map: dict[str, int],
    processed_joints: set[str],
    excluded_articulation_joints: dict[str, wp.transform],
    articulation_has_self_collision: dict[int, bool],
    builder_custom_attr_articulation: list[ModelBuilder.CustomAttribute],
    incoming_world_xform: wp.transform,
    override_root_xform: bool,
    bodies_follow_joint_ordering: bool,
    joint_ordering: Literal["bfs", "dfs"] | None,
    parent_body: int,
    floating: bool | None,
    base_joint: dict[str, Any] | None,
    enable_self_collisions: bool,
    ignore_paths: list[str],
    legacy_ignore_paths: bool,
    collect_schema_attrs: bool,
    verbose: bool,
    warn_invalid_desc: Callable[..., bool],
    parse_body: Callable[..., int | dict[str, Any]],
    add_body: Callable[..., int],
    resolve_joint_parent_child: Callable[..., Any],
    parse_joint: Callable[..., int | None],
    parse_merged_joints: Callable[..., int | None],
    import_attached_cables: Callable[[list[str]], None],
) -> None:
    """Parse articulation descriptions in their existing order.

    The mutable maps and sets are shared with the remaining importer passes.
    Body and joint helpers retain their source reads and builder side effects;
    attached cables are imported immediately after articulation finalization.
    """
    from pxr import Sdf, UsdPhysics

    parent_prim = None

    def is_tree_joint(joint_path: Sdf.Path) -> bool:
        joint_key = str(joint_path)
        return (
            joint_key not in mjc_equality_connect_or_weld_paths
            and not joint_descriptions[joint_key].excludeFromArticulation
        )

    # Excluded joints include their far endpoint in OpenUSD's articulatedBodies.
    # Keep it with the articulation that reaches it or contains it under its root.
    articulation_roots = [path for path, _ in articulation_entries]
    tree_bodies = {
        str(body)
        for _, desc in articulation_entries
        for joint_path in desc.articulatedJoints
        if is_tree_joint(joint_path)
        for body in (joint_descriptions[str(joint_path)].body0, joint_descriptions[str(joint_path)].body1)
    }
    for path, desc in articulation_entries:
        if warn_invalid_desc(path, desc):
            continue
        articulation_path = str(path)
        if any(re.match(p, articulation_path) for p in ignore_paths):
            continue
        articulation_prim = stage.GetPrimAtPath(path)
        articulation_root_xform = usd.get_transform(articulation_prim, local=False, xform_cache=xform_cache)
        root_joint_xform = (
            incoming_world_xform if override_root_xform else incoming_world_xform * articulation_root_xform
        )
        # Collect engine-specific attributes for the articulation root on first encounter
        if collect_schema_attrs:
            R.collect_prim_attrs(articulation_prim)
            # Also collect on the parent prim (e.g. Xform with PhysxArticulationAPI)
            try:
                parent_prim = articulation_prim.GetParent()
            except Exception:
                parent_prim = None
            if parent_prim is not None and parent_prim.IsValid():
                R.collect_prim_attrs(parent_prim)

        # Extract custom attributes for articulation frequency from the articulation root prim
        # (the one with PhysicsArticulationRootAPI, typically the articulation_prim itself or its parent)
        articulation_custom_attrs = {}
        # First check if articulation_prim itself has the PhysicsArticulationRootAPI
        if articulation_prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            if verbose:
                logger.info("Extracting articulation custom attributes from %s", articulation_prim.GetPath())
            articulation_custom_attrs = usd.get_custom_attribute_values(
                articulation_prim, builder_custom_attr_articulation
            )
        # If not, check the parent prim
        elif parent_prim is not None and parent_prim.IsValid() and parent_prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            if verbose:
                logger.info("Extracting articulation custom attributes from parent %s", parent_prim.GetPath())
            articulation_custom_attrs = usd.get_custom_attribute_values(parent_prim, builder_custom_attr_articulation)
        if verbose and articulation_custom_attrs:
            logger.info("Extracted articulation custom attributes: %s", articulation_custom_attrs)
        body_data = {}
        tree_body_paths = set()
        excluded_local_bodies = set()
        for joint_path in desc.articulatedJoints:
            joint_desc = joint_descriptions[str(joint_path)]
            endpoints = (joint_desc.body0, joint_desc.body1)
            if is_tree_joint(joint_path):
                tree_body_paths.update(str(body) for body in endpoints)
            elif Sdf.Path.emptyPath not in endpoints:
                # USD may omit the local endpoint of an excluded joint.
                excluded_local_bodies.update(
                    body for body in endpoints if body.HasPrefix(path) and str(body) in body_specs
                )
        body_ids = {}
        body_labels = []
        current_body_id = 0
        art_bodies = []
        if verbose:
            logger.info("Bodies under articulation %s:%s", path, "".join(f"\n\t{p!s}" for p in desc.articulatedBodies))
        articulated_bodies = list(desc.articulatedBodies)
        if any(p != Sdf.Path.emptyPath for p in articulated_bodies):
            # USD lists a link only as the neighbor of another link, which misses a link whose joints
            # all lead to the world. Alone, such a link stays outside the articulations.
            world_links = set()
            for p in desc.articulatedJoints:
                joint_desc = joint_descriptions[str(p)]
                for body, other in ((joint_desc.body0, joint_desc.body1), (joint_desc.body1, joint_desc.body0)):
                    if other == Sdf.Path.emptyPath and str(body) in body_specs:
                        world_links.add(body)
            if not world_links.issubset(articulated_bodies):
                articulated_bodies = sorted({*articulated_bodies, *world_links})
        articulated_bodies.extend(sorted(excluded_local_bodies.difference(articulated_bodies)))
        for p in articulated_bodies:
            if p == Sdf.Path.emptyPath:
                continue
            key = str(p)
            if key in ignored_body_paths:
                continue
            if key not in tree_body_paths and not p.HasPrefix(path):
                if key not in body_specs or key in tree_bodies or any(p.HasPrefix(root) for root in articulation_roots):
                    continue

            usd_prim = stage.GetPrimAtPath(p)
            if collect_schema_attrs:
                # Collect on each articulated body prim encountered
                R.collect_prim_attrs(usd_prim)

            if key in body_specs:
                body_desc = body_specs[key]
                body_world = usd.get_transform(usd_prim, local=False, xform_cache=xform_cache)
                if override_root_xform:
                    # Strip the articulation root's world-space pose and rebase at the user-specified xform.
                    body_in_root_frame = wp.transform_inverse(articulation_root_xform) * body_world
                    desired_world = incoming_world_xform * body_in_root_frame
                else:
                    desired_world = incoming_world_xform * body_world
                art_root_for_visuals = articulation_root_xform if override_root_xform else None
                if bodies_follow_joint_ordering:
                    # we just parse the body information without yet adding it to the builder
                    body_data[current_body_id] = parse_body(
                        body_desc,
                        stage.GetPrimAtPath(p),
                        add_body_to_builder=False,
                        articulation_root_xform=art_root_for_visuals,
                        origin=desired_world,
                    )
                else:
                    # look up description and add body to builder
                    bid: int = parse_body(  # pyright: ignore[reportAssignmentType]
                        body_desc,
                        stage.GetPrimAtPath(p),
                        add_body_to_builder=True,
                        articulation_root_xform=art_root_for_visuals,
                        origin=desired_world,
                    )
                    if bid >= 0:
                        art_bodies.append(bid)
                # remove body spec once we inserted it
                del body_specs[key]

            body_ids[key] = current_body_id
            body_labels.append(key)
            current_body_id += 1

        if len(body_ids) == 0:
            # no bodies under the articulation or we ignored all of them
            continue

        # determine the joint graph for this articulation
        joint_plan = _ArticulationJointPlan()
        for p in desc.articulatedJoints:
            joint_path = str(p)
            joint_desc = joint_descriptions[joint_path]
            if joint_path in mjc_equality_connect_or_weld_paths:
                if verbose:
                    logger.info("Skipping equality connect/weld joint '%s' from articulation joint graph", joint_path)
                continue
            # Filtering a joint in the middle of a chain splits the articulation.
            if any(re.match(p, joint_path) for p in ignore_paths):
                continue
            if str(joint_desc.body0) in ignored_body_paths:
                continue
            if str(joint_desc.body1) in ignored_body_paths:
                continue
            if joint_desc.excludeFromArticulation:
                joint_plan.joint_excluded.add(joint_path)
                continue
            parent_id, child_id = resolve_joint_parent_child(joint_desc, body_ids, get_transforms=False)  # pyright: ignore[reportAssignmentType]
            joint_plan.add_joint(joint_path, parent_id, child_id, excluded=False)

        joint_names = joint_plan.joint_names
        joint_edges = joint_plan.joint_edges
        joint_excluded = joint_plan.joint_excluded
        merged_joint_groups = joint_plan.merged_joint_groups

        articulation_ids: set[int] = set()

        joint_orders = joint_plan.get_joint_orders(joint_ordering, verbose=verbose)

        if joint_orders:
            # insert the bodies in the order of the joints
            if bodies_follow_joint_ordering:
                inserted_bodies = set()
                for jid in itertools.chain.from_iterable(joint_orders):
                    parent, child = joint_edges[jid]
                    if parent >= 0 and parent not in inserted_bodies:
                        b = add_body(**body_data[parent])
                        inserted_bodies.add(parent)
                        art_bodies.append(b)
                        path_body_map[body_data[parent]["label"]] = b
                    if child >= 0 and child not in inserted_bodies:
                        b = add_body(**body_data[child])
                        inserted_bodies.add(child)
                        art_bodies.append(b)
                        path_body_map[body_data[child]["label"]] = b

        # Each connected component of the joint graph becomes its own articulation.
        for component, sorted_joints in enumerate(joint_orders):
            articulation_joint_indices = []
            first_joint_parent = joint_edges[sorted_joints[0]][0]
            if first_joint_parent != -1:
                # the mechanism is floating since there is no joint connecting it to the world
                # we explicitly add a joint connecting the first body in the articulation to the world
                # (or to parent_body if specified) to make sure generalized-coordinate solvers can simulate it
                base_parent = parent_body
                if bodies_follow_joint_ordering:
                    child_body = body_data[first_joint_parent]
                    child_body_id = path_body_map[child_body["label"]]
                else:
                    child_body_id = art_bodies[first_joint_parent]
                # Compute parent_xform to preserve imported pose when attaching to parent_body
                parent_xform = None
                if base_parent != -1:
                    # When parent_body is specified, use incoming_world_xform as parent-relative offset
                    parent_xform = incoming_world_xform
                base_joint_id = builder._add_base_joint(
                    child_body_id,
                    floating=floating,
                    base_joint=base_joint,
                    parent=base_parent,
                    parent_xform=parent_xform,
                )
                articulation_joint_indices.append(base_joint_id)

            # insert the remaining joints in topological order
            for joint_id, i in enumerate(sorted_joints):
                if joint_edges[i][0] == -1:
                    # Each world-facing joint needs the import placement, but root
                    # mobility overrides apply only to the first joint.
                    if joint_id == 0 and (base_joint is not None or floating is not None):
                        # Get the child body of the root joint
                        root_joint_child = joint_edges[sorted_joints[0]][1]
                        if bodies_follow_joint_ordering:
                            child_body = body_data[root_joint_child]
                            child_body_id = path_body_map[child_body["label"]]
                        else:
                            child_body_id = art_bodies[root_joint_child]
                        base_parent = parent_body
                        # Compute parent_xform to preserve imported pose
                        parent_xform = None
                        if base_parent != -1:
                            # When parent_body is specified, use incoming_world_xform as parent-relative offset
                            parent_xform = incoming_world_xform
                        else:
                            # body_q is already in world space, use it directly
                            parent_xform = builder.body_q[child_body_id]
                        base_joint_id = builder._add_base_joint(
                            child_body_id,
                            floating=floating,
                            base_joint=base_joint,
                            parent=base_parent,
                            parent_xform=parent_xform,
                        )
                        articulation_joint_indices.append(base_joint_id)
                        group = merged_joint_groups.get(joint_names[i])
                        if group is not None:
                            processed_joints.update(group)
                        else:
                            processed_joints.add(joint_names[i])
                        continue  # Skip parsing the USD's root joint
                    # When body0 maps to world the physics API may resolve
                    # localPose0 into world space (baking the non-body prim's
                    # transform). JointDesc.body0 returns "" for non-rigid
                    # targets, so we attempt to look up the prim directly.
                    root_joint_desc = joint_descriptions[joint_names[i]]
                    b0 = str(root_joint_desc.body0)
                    b1 = str(root_joint_desc.body1)
                    # Determine the world-facing side from this articulation's body set.
                    # path_body_map includes previously imported articulations, so using
                    # it here can misidentify the world-side path for the current root
                    # joint when b0 references an external rigid body.
                    if b0 not in body_ids:
                        world_body_path = b0
                    elif b1 not in body_ids:
                        world_body_path = b1
                    else:
                        # Defensive fallback; root joints should have exactly one side
                        # outside the articulation.
                        world_body_path = b0
                    group = merged_joint_groups.get(joint_names[i])
                    recovered_world_frame = False
                    world_body_prim = stage.GetPrimAtPath(world_body_path) if world_body_path else None
                    if world_body_prim is not None and world_body_prim.IsValid():
                        world_body_xform = usd.get_transform(world_body_prim, local=False, xform_cache=xform_cache)
                    elif root_joint_desc.type in (
                        UsdPhysics.ObjectType.SphericalJoint,
                        UsdPhysics.ObjectType.DistanceJoint,
                    ):
                        # Relative rotation or separated anchors cannot determine a
                        # joint's world frame from its child without changing zero.
                        # Their coordinates are initialized from the imported poses.
                        world_body_xform = wp.transform_identity()
                    elif (group is None or len(group) == 1) and root_joint_desc.type in (
                        UsdPhysics.ObjectType.PrismaticJoint,
                        UsdPhysics.ObjectType.RevoluteJoint,
                    ):
                        # A scalar joint has an authored zero even without a world-side prim.
                        # Derive its missing coordinate from the placed child, not vice versa.
                        world_body_xform = wp.transform_identity()
                    else:
                        # body0/body1 can resolve to world with an empty path (""),
                        # leaving no world-side prim to query.
                        # If the authored world-side local pose is identity, recover
                        # the missing world-side frame from the resolved child body
                        # pose and local poses so root-joint FK stays consistent with
                        # imported body_q.
                        # If the world-side local pose is non-identity, keep the
                        # previous identity fallback: USD often bakes non-rigid world
                        # anchors directly into localPose0/localPose1 in this case.
                        _, child_local_id, parent_tf, child_tf = resolve_joint_parent_child(  # pyright: ignore[reportAssignmentType]
                            root_joint_desc,
                            body_ids,
                            get_transforms=True,
                        )
                        assert parent_tf is not None and child_tf is not None
                        identity_tf = wp.transform_identity()
                        parent_pos = np.array(parent_tf.p, dtype=float)
                        parent_quat = np.array(parent_tf.q, dtype=float)
                        identity_pos = np.array(identity_tf.p, dtype=float)
                        identity_quat = np.array(identity_tf.q, dtype=float)
                        parent_pos_is_identity = np.allclose(parent_pos, identity_pos, atol=1e-6)
                        # q and -q represent the same rotation
                        parent_rot_is_identity = abs(np.dot(parent_quat, identity_quat)) > 1.0 - 1e-6
                        if parent_pos_is_identity and parent_rot_is_identity and 0 <= child_local_id < len(body_labels):
                            child_path = body_labels[child_local_id]
                            child_prim = stage.GetPrimAtPath(child_path)
                        else:
                            child_prim = None
                        if child_prim is not None and child_prim.IsValid():
                            child_world_xform = usd.get_transform(child_prim, local=False, xform_cache=xform_cache)
                            world_body_xform = child_world_xform * child_tf * wp.transform_inverse(parent_tf)
                            recovered_world_frame = True
                        else:
                            world_body_xform = wp.transform_identity()
                    root_frame_xform = (
                        wp.transform_inverse(articulation_root_xform)
                        if override_root_xform
                        else wp.transform_identity()
                    )
                    root_incoming_xform = incoming_world_xform * root_frame_xform * world_body_xform
                    if group is not None and len(group) > 1:
                        joint = parse_merged_joints(group, incoming_xform=root_incoming_xform)
                    else:
                        joint = parse_joint(
                            joint_descriptions[joint_names[i]],
                            incoming_xform=root_incoming_xform,
                        )
                    if (
                        joint is not None
                        and recovered_world_frame
                        and builder.joint_parent[joint] == -1
                        and builder.joint_type[joint] == JointType.D6
                    ):
                        motion = _initial_joint_motion(builder, joint)
                        if motion is not None:
                            # The recovered frame is at the child's initial pose, not
                            # the joint's zero. Remove its motion before FK applies it.
                            builder.joint_X_p[joint] = builder.joint_X_p[joint] * wp.transform_inverse(motion)
                else:
                    group = merged_joint_groups.get(joint_names[i])
                    if group is not None and len(group) > 1:
                        joint = parse_merged_joints(group)
                    else:
                        joint = parse_joint(
                            joint_descriptions[joint_names[i]],
                        )
                if joint is not None:
                    articulation_joint_indices.append(joint)
                    processed_joints.add(joint_names[i])
                    # Mark all paths in the group as processed
                    group = merged_joint_groups.get(joint_names[i])
                    if group is not None:
                        for gp in group:
                            processed_joints.add(gp)

            # Create the articulation from all collected joints
            if articulation_joint_indices:
                component_bodies = {body for i in sorted_joints for body in joint_edges[i] if body >= 0}
                # The part with the root body, or else the first one, keeps the articulation's label.
                # The others are named after their root body.
                if body_ids.get(articulation_path, -1) in component_bodies or (
                    component == 0 and articulation_path not in body_ids
                ):
                    articulation_label = articulation_path
                else:
                    articulation_label = body_labels[first_joint_parent]
                builder._finalize_imported_articulation(
                    joint_indices=articulation_joint_indices,
                    parent_body=parent_body,
                    articulation_label=articulation_label,
                    custom_attributes=articulation_custom_attrs,
                )
                articulation_ids.add(builder.joint_articulation[articulation_joint_indices[0]])
                import_attached_cables([body_labels[i] for i in sorted(component_bodies)])

        # Bodies without joints get a joint to the world (or to parent_body) and their own articulation,
        # so that floating, base_joint and parent_body apply to them as well.
        jointed_bodies = {body for edge in joint_edges for body in edge}
        for i in body_ids.values():
            if i in jointed_bodies or (legacy_ignore_paths and joint_edges):
                continue
            child_body_id = add_body(**body_data[i]) if bodies_follow_joint_ordering else art_bodies[i]
            joint_id = builder._add_base_joint(
                child_body_id,
                floating=floating,
                base_joint=base_joint,
                parent=parent_body,
                # With parent_body, the incoming transform is the offset relative to the parent.
                parent_xform=incoming_world_xform if parent_body != -1 else None,
            )
            # The free joint's coordinates are initialized from the child's body_q.
            builder._finalize_imported_articulation(
                joint_indices=[joint_id],
                parent_body=parent_body,
                articulation_label=body_labels[i],
                custom_attributes=articulation_custom_attrs,
            )
            articulation_ids.add(builder.joint_articulation[joint_id])
            import_attached_cables([body_labels[i]])

        # Defer external constraints until later bodies and cables have extended their
        # articulations. Reserve these paths so the orphan-joint pass does not emit them.
        for joint_path in sorted(joint_excluded):
            excluded_articulation_joints[joint_path] = root_joint_xform
        processed_joints.update(joint_excluded)

        self_collisions = bool(
            R.get_value(
                articulation_prim,
                prim_type=PrimType.ARTICULATION,
                key="self_collision_enabled",
                default=enable_self_collisions,
                verbose=verbose,
            )
        )
        for articulation in articulation_ids:
            articulation_has_self_collision[articulation] = self_collisions
