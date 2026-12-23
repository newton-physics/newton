# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Collect and apply USD collision filters at the importer's existing phases."""

from __future__ import annotations

import collections
import itertools
import re
import warnings
from typing import TYPE_CHECKING

from ..core._warnings import _external_warning_stacklevel
from ..exceptions import NewtonWarning
from ..geometry import ShapeFlags

if TYPE_CHECKING:
    from pxr import Usd

    from ..sim.builder import ModelBuilder


def _apply_collision_groups(
    builder: ModelBuilder,
    stage: Usd.Stage,
    imported_rigid_collider_groups: dict[str, tuple[str, ...]],
    path_shape_map: dict[str, int],
) -> None:
    """Apply USD collision groups once the imported rigid collider shapes exist."""
    from pxr import Sdf, UsdPhysics

    # Lower OpenUSD collision groups to explicit Newton filter pairs. Group colliders by their
    # complete membership signature so table queries scale with the number of distinct group
    # combinations, while materializing only the pairs that OpenUSD actually disables.
    if imported_rigid_collider_groups:
        colliders_by_groups: dict[tuple[str, ...], list[tuple[str, int]]] = collections.defaultdict(list)
        for collider_path, collision_groups in imported_rigid_collider_groups.items():
            shape_id = path_shape_map[collider_path]
            if builder.shape_flags[shape_id] & ShapeFlags.COLLIDE_SHAPES:
                colliders_by_groups[collision_groups].append((collider_path, shape_id))

        # Empty memberships always collide; unrelated stage groups cannot change that.
        if not any(colliders_by_groups):
            return

        collision_group_table = UsdPhysics.CollisionGroup.ComputeCollisionGroupTable(stage)
        inverted_groups: set[str] = set()
        groups_by_merge_name: dict[str, set[str]] = collections.defaultdict(set)
        group_merge_names: dict[str, str] = {}
        for prim in stage.Traverse():
            if not prim.IsA(UsdPhysics.CollisionGroup):
                continue
            group = UsdPhysics.CollisionGroup(prim)
            group_path = str(prim.GetPath())
            if group.GetInvertFilteredGroupsAttr().Get():
                inverted_groups.add(group_path)
            merge_name = group.GetMergeGroupNameAttr().Get() or ""
            group_merge_names[group_path] = merge_name
            if merge_name:
                groups_by_merge_name[merge_name].add(group_path)

        def _groups_collide(groups_a: tuple[str, ...], groups_b: tuple[str, ...]) -> bool:
            if groups_a and groups_b:
                return all(
                    collision_group_table.IsCollisionEnabled(Sdf.Path(group_a), Sdf.Path(group_b))
                    for group_a in groups_a
                    for group_b in groups_b
                )
            groups = groups_a or groups_b
            for group_path in groups:
                merge_name = group_merge_names.get(group_path, "")
                effective_groups = groups_by_merge_name[merge_name] if merge_name else (group_path,)
                if any(effective_group in inverted_groups for effective_group in effective_groups):
                    return False
            return True

        existing_filter_pairs = set(builder._materialized_filter_template())
        group_classes = sorted(colliders_by_groups.items())
        for class_index_a, (groups_a, colliders_a) in enumerate(group_classes):
            for class_index_b in range(class_index_a, len(group_classes)):
                groups_b, colliders_b = group_classes[class_index_b]
                if class_index_a == class_index_b:
                    if len(colliders_a) < 2:
                        continue
                    collider_pairs = itertools.combinations(colliders_a, 2)
                else:
                    collider_pairs = itertools.product(colliders_a, colliders_b)

                if _groups_collide(groups_a, groups_b):
                    continue
                for (_, shape_a), (_, shape_b) in collider_pairs:
                    if shape_a == shape_b:
                        continue
                    pair = (shape_a, shape_b) if shape_a < shape_b else (shape_b, shape_a)
                    if pair not in existing_filter_pairs:
                        existing_filter_pairs.add(pair)
                        builder.add_shape_collision_filter_pair(*pair)


def _apply_filtered_pairs(
    builder: ModelBuilder,
    stage: Usd.Stage,
    authored_filtered_targets: dict[str, list[str]],
    *,
    path_articulation_bodies: dict[str, set[str]],
    root_path: str,
    ignore_paths: list[str],
    path_shape_map: dict[str, int],
    path_body_map: dict[str, int],
    path_cable_map: dict[str, tuple[list[int], list[int]]],
    path_cloth_map: dict[str, dict[str, tuple[int, int]]],
    path_soft_map: dict[str, dict[str, tuple[int, int]]],
    body_owner: dict[str, str],
) -> None:
    """Apply authored pairs after rigid shapes, cables, and element filters exist."""

    def _resolve_collision_shape_ids(path: str) -> tuple[list[int], str | None]:
        """Resolve a filtered-pair endpoint to Newton shape indices, or an unsupported reason.

        Endpoint ownership comes only from the import maps (never path-prefix matching). A valid
        imported articulation is every colliding shape of its links, even when its prim is also a
        collider or body; a native collider is one shape, a rigid body or cable is all of its
        shapes, and a deformable body prim resolves through its simulation geometry. Cloth and
        volume deformables are particles, which Newton's shape filter pairs cannot express.
        """
        if path in path_articulation_bodies:
            shape_ids = sorted(
                shape
                for body in path_articulation_bodies[path]
                for shape in builder.body_shapes.get(path_body_map[body], [])
                if builder.shape_flags[shape] & ShapeFlags.COLLIDE_SHAPES
            )
            if not shape_ids:
                return [], "it is an articulation with no colliding shapes"
            return shape_ids, None
        if path in path_shape_map:
            return [path_shape_map[path]], None
        if path in path_body_map:
            return sorted(set(builder.body_shapes.get(path_body_map[path], []))), None
        if path in path_cable_map:
            shape_ids: set[int] = set()
            for cable_body in path_cable_map[path][0]:
                shape_ids.update(builder.body_shapes.get(cable_body, []))
            return sorted(shape_ids), None
        owner_path = body_owner.get(path)
        if owner_path is not None and owner_path != path:
            return _resolve_collision_shape_ids(owner_path)
        if path in path_cloth_map:
            return [], "it is a cloth particle deformable, and standard particle collision filters are not supported"
        if path in path_soft_map:
            return [], "it is a volume particle deformable, and standard particle collision filters are not supported"
        target_prim = stage.GetPrimAtPath(path)
        if not target_prim or not target_prim.IsValid():
            return [], "the target path does not exist"
        if root_path != "/" and path != root_path and not path.startswith(root_path.rstrip("/") + "/"):
            return [], f"it is outside the imported root_path {root_path}"
        return [], "it produced no collision participant (it may be disabled, ignored, malformed, or non-colliding)"

    def _colliding_shape_ids(path: str) -> tuple[list[int], str | None]:
        """Resolve an endpoint to its colliding shapes, or the reason it has none."""
        shape_ids, reason = _resolve_collision_shape_ids(path)
        if reason is not None:
            return [], reason
        colliding = [shape for shape in shape_ids if builder.shape_flags[shape] & ShapeFlags.COLLIDE_SHAPES]
        if not colliding:
            return [], "its shapes are disabled or visual-only" if shape_ids else "it has no collision shapes"
        return colliding, None

    # Apply each source's targets: every native shape and cable capsule exists now, and the
    # deformable maps allow precise unsupported diagnostics. Shape indices are stable from here
    # on (collapse_fixed_joints only remaps bodies). Seed the dedup set from the builder so pairs
    # the element-filter pass already added, or reciprocal authoring, are not appended again.
    if not authored_filtered_targets:
        return
    existing_filter_pairs = set(builder._materialized_filter_template())
    for source in sorted(authored_filtered_targets):
        if any(re.match(pattern, source) for pattern in ignore_paths):
            continue
        targets = [target for target in authored_filtered_targets[source] if target != source]
        if not targets:
            continue
        source_shapes, source_reason = _colliding_shape_ids(source)
        # (target, the prim the reason is about, reason) for each target whose pairs were not imported.
        skipped: list[tuple[str, str, str]] = []
        for target in targets:
            if source_reason is not None:
                skipped.append((target, source, source_reason))
                continue
            target_shapes, target_reason = _colliding_shape_ids(target)
            if target_reason is not None:
                skipped.append((target, target, target_reason))
                continue
            for shape1 in source_shapes:
                for shape2 in target_shapes:
                    if shape1 == shape2:
                        continue
                    pair = (shape1, shape2) if shape1 < shape2 else (shape2, shape1)
                    if pair not in existing_filter_pairs:
                        existing_filter_pairs.add(pair)
                        builder.add_shape_collision_filter_pair(*pair)
        if not skipped:
            continue
        target, subject, reason = skipped[0]
        message = f"{source} <-> {target}: physics:filteredPairs was not imported because {subject}: {reason}."
        if len(targets) > 1:
            message += f" {len(skipped)} of {len(targets)} targets of {source} were skipped"
            if len(skipped) > 1:
                message += "; also " + "; ".join(
                    f"{t} ({r})" if s == t else f"{t} ({s}: {r})" for t, s, r in skipped[1:_WARNING_SAMPLE]
                )
                if len(skipped) > _WARNING_SAMPLE:
                    message += f" and {len(skipped) - _WARNING_SAMPLE} more"
            message += "."
        warnings.warn(message, NewtonWarning, stacklevel=_external_warning_stacklevel())


# Skipped targets one filteredPairs warning names; the rest are counted.
_WARNING_SAMPLE = 4
