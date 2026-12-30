# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...geometry import GeoType, ShapeFlags
from ...sim import Model
from ...sim.shape_contact_pairs import _PAIR_CHUNK_SIZE
from .collision_masks import (
    NEWTON_COLLISION_MASK_MAX_SHAPE_COUNT,
    CollisionGraphCompileResult,
    _group_pair_allowed,
    compile_newton_collision_graph,
    compile_newton_collision_groups,
)
from .condim import resolve_shape_condim


@dataclass(frozen=True)
class ShapeLayout:
    """Corresponding Newton shapes in the shared MuJoCo topology."""

    representative_shapes: np.ndarray
    """One existing Newton shape per slot, used to compile the template."""

    world_shapes: np.ndarray
    """Newton shape indices [world, slot], with -1 for absent meshes."""

    body_indices: np.ndarray
    """Template Newton body index per slot, with -1 for static shapes."""

    colliders: np.ndarray
    """Whether the shape in any world collides, per slot."""

    @property
    def has_missing_shapes(self) -> bool:
        return bool(np.any(self.world_shapes < 0))

    def select(self, slots: np.ndarray) -> ShapeLayout:
        return ShapeLayout(
            self.representative_shapes[slots],
            self.world_shapes[:, slots],
            self.body_indices[slots],
            self.colliders[slots],
        )


def build_shape_layout(
    model: Model,
    *,
    skip_visual_only_geoms: bool,
    include_sites: bool,
    required_shapes: set[int],
    match_collision_flags: bool,
) -> ShapeLayout:
    """Match shapes by body and shared geom properties, padding only mesh slots.

    Collision flags only need to match when native MuJoCo contacts use them, since
    all worlds share each slot's contype and conaffinity.
    """
    worlds = model.shape_world.numpy()
    bodies = model.shape_body.numpy()
    types = model.shape_type.numpy()
    # A variant row keeps its role (collider, visual, or site) for every variant it can hold, but
    # may be empty when the solver is built.
    flags = model._shape_option_flags() if model._has_variant_rows else model.shape_flags.numpy()
    body_count = model.body_count // model.world_count
    local_bodies = bodies.copy()
    local_bodies[bodies >= 0] %= body_count
    attrs = getattr(model, "mujoco", None)
    condim = resolve_shape_condim(model)
    priority = (
        attrs.geom_priority.numpy() if hasattr(attrs, "geom_priority") else np.zeros(model.shape_count, dtype=int)
    )
    mesh_types = (GeoType.MESH, GeoType.CONVEX_MESH)
    sites = (flags & int(ShapeFlags.SITE)) != 0
    colliders = (flags & int(ShapeFlags.COLLIDE_SHAPES)) != 0
    slot_types = np.where(np.isin(types, mesh_types) & ~sites, int(GeoType.MESH), types)
    columns = [local_bodies, slot_types, sites, condim, priority]
    if match_collision_flags:
        columns.append(colliders)
    properties = np.column_stack(columns)
    starts = model.shape_world_start.numpy()
    counts = np.diff(starts[:-1])
    matching_layout = np.all(counts == counts[0])
    if matching_layout:
        world_properties = properties[starts[0] : starts[-2]].reshape(model.world_count, counts[0], properties.shape[1])
        matching_layout = np.all(world_properties == world_properties[:1])
    if matching_layout:
        representatives = np.flatnonzero(worlds <= 0).astype(np.int32)
        mapping = np.tile(representatives, (model.world_count, 1))
        mapping[:, worlds[representatives] == 0] += (starts[:-2] - starts[0])[:, None]
    else:
        # Convert in bulk to avoid NumPy scalar operations for every shape.
        properties = properties.tolist()
        ordinals = [{} for _ in range(model.world_count)]
        slots = {}
        for shape, world in enumerate(worlds.tolist()):
            if world < 0:
                slot_key = ("global", shape)
            else:
                key = tuple(properties[shape])
                ordinal = ordinals[world].get(key, 0)
                ordinals[world][key] = ordinal + 1
                slot_key = (*key, ordinal)
            slots.setdefault(slot_key, []).append((world, shape))
        representatives = np.asarray([shapes[0][1] for shapes in slots.values()], dtype=np.int32)
        mapping = np.full((model.world_count, len(slots)), -1, dtype=np.int32)
        for column, shapes in enumerate(slots.values()):
            for world, shape in shapes:
                mapping[slice(None) if world < 0 else world, column] = shape

    slot_colliders = np.any(colliders[mapping] & (mapping >= 0), axis=0)
    keep = np.where(sites[representatives], include_sites, (not skip_visual_only_geoms) | slot_colliders)
    if required_shapes:
        keep |= np.isin(representatives, list(required_shapes))
    representatives, mapping, slot_colliders = representatives[keep], mapping[:, keep], slot_colliders[keep]
    for column in np.flatnonzero(np.any(mapping < 0, axis=0)):
        shape = representatives[column]
        if types[shape] not in mesh_types or sites[shape]:
            missing_world = int(np.flatnonzero(mapping[:, column] < 0)[0])
            if model._has_variant_rows and model._shape_variant_row.numpy()[shape]:
                raise ValueError(
                    f"SolverMuJoCo found different body variants in world 0 and world {missing_world} for "
                    f"{model.shape_label[shape]!r}; construct it before selecting different variants per world."
                )
            raise ValueError(
                f"SolverMuJoCo shape types mismatch at position {column}: "
                f"world {missing_world} has no matching shape for {model.shape_label[shape]!r}. "
                "Only mesh geoms support differing counts; body, type, friction mode (condim) and priority must match for other shapes"
                + (", as must collision flags with native MuJoCo contacts." if match_collision_flags else ".")
            )
    return ShapeLayout(representatives, mapping, local_bodies[representatives], slot_colliders)


def compile_layout_collision_masks(model: Model, layout: ShapeLayout) -> CollisionGraphCompileResult:
    """Map shared collision groups and cross-body exclusions into geom slots."""
    count = len(layout.representative_shapes)
    groups = model.shape_collision_group.numpy()
    slot_groups = groups[layout.representative_shapes]
    present = layout.world_shapes >= 0
    if np.any(groups[layout.world_shapes[present]] != np.broadcast_to(slot_groups, present.shape)[present]):
        raise ValueError("Native MuJoCo collision groups must match across corresponding geom slots.")

    shape_to_slot = np.full(model.shape_count, -1, dtype=np.int32)
    shape_to_slot[layout.world_shapes[present]] = np.broadcast_to(np.arange(count), present.shape)[present]
    pairs = model.shape_collision_filter_pairs_array()
    worlds = model.shape_world.numpy()[pairs]
    pairs = pairs[(worlds[:, 0] == worlds[:, 1]) | np.any(worlds < 0, axis=1)]
    excluded = shape_to_slot[pairs]
    excluded = excluded[np.all(excluded >= 0, axis=1)]
    # MuJoCo already suppresses same-body contacts, regardless of hull count.
    excluded = excluded[layout.body_indices[excluded[:, 0]] != layout.body_indices[excluded[:, 1]]]
    excluded = np.unique(np.sort(excluded, axis=1), axis=0)
    if len(excluded):
        for world, shapes in enumerate(layout.world_shapes):
            pairs = shapes[excluded]
            pairs = pairs[np.all(pairs >= 0, axis=1)]
            if not np.all(model.shape_collision_filter_mask(pairs)):
                raise ValueError(
                    f"SolverMuJoCo collision filters differ in world {world}; "
                    "native MuJoCo requires shared exclusions for corresponding geom slots."
                )
    result = compile_newton_collision_graph(
        slot_groups,
        excluded_pairs=excluded,
        max_shape_count=NEWTON_COLLISION_MASK_MAX_SHAPE_COUNT if len(excluded) else None,
        max_excluded_pair_count=None,
    )
    if not result.exact:
        raise ValueError(
            "The heterogeneous geom collision graph exceeds the MuJoCo mask compiler's capacity. "
            "Simplify the collision filters or use use_mujoco_contacts=False."
        )
    return result


def compile_static_collision_exceptions(model: Model, layout: ShapeLayout, *, reserve_flex_bit: bool = False):
    """Represent selective world-geom filters using excludes and restored pairs.

    Return ``None`` when no world-owned shape has an effective cross-body filter.
    Shape indices in the result refer to the representative world. Reserve one
    unused contype bit when flexes need their own collision mask.
    """
    static_slots = np.flatnonzero(layout.body_indices < 0)
    if not len(static_slots):
        return None

    moving_slots = np.flatnonzero(layout.body_indices >= 0)
    if not len(moving_slots):
        return None
    groups = model.shape_collision_group.numpy()
    slot_groups = groups[layout.representative_shapes]
    moving_groups = slot_groups[moving_slots]

    # Probe only potentially effective static/body pairs, one static slot and
    # world at a time. A colliding ground alone is not a static exception, and
    # unpacking the global filter store here scales with every replica.
    has_static_filter = False
    for static_slot in static_slots:
        group = int(slot_groups[static_slot])
        if group > 0:
            eligible = (moving_groups == group) | (moving_groups < 0)
        elif group < 0:
            eligible = (moving_groups != 0) & (moving_groups != group)
        else:
            continue
        candidates = moving_slots[eligible]
        if not len(candidates):
            continue
        for shapes in layout.world_shapes:
            static_shape = shapes[static_slot]
            if static_shape < 0:
                continue
            for start in range(0, len(candidates), _PAIR_CHUNK_SIZE):
                moving_shapes = shapes[candidates[start : start + _PAIR_CHUNK_SIZE]]
                if np.any(moving_shapes < 0):
                    moving_shapes = moving_shapes[moving_shapes >= 0]
                if not len(moving_shapes):
                    continue
                pairs = np.column_stack((np.full(len(moving_shapes), static_shape), moving_shapes))
                if np.any(model.shape_collision_filter_mask(pairs)):
                    has_static_filter = True
                    break
            if has_static_filter:
                break
        if has_static_filter:
            break
    if not has_static_filter:
        return None

    bodies = layout.body_indices
    present = layout.world_shapes >= 0

    if np.any(groups[layout.world_shapes[present]] != np.broadcast_to(slot_groups, present.shape)[present]):
        raise ValueError("Native MuJoCo collision groups must match across corresponding geom slots.")
    # Enumerate each moving body's slots against static slots and later bodies.
    # This avoids static/static and same-body pairs and bounds query scratch.
    excluded_chunks = []
    moving_bodies = bodies[moving_slots]
    for body in np.unique(moving_bodies):
        first = moving_slots[moving_bodies == body]
        second = np.flatnonzero((bodies < 0) | (bodies > body))
        if not len(second):
            continue
        rows_per_chunk = max(1, _PAIR_CHUNK_SIZE // len(second))
        for start in range(0, len(first), rows_per_chunk):
            rows = first[start : start + rows_per_chunk]
            for column_start in range(0, len(second), _PAIR_CHUNK_SIZE):
                columns = second[column_start : column_start + _PAIR_CHUNK_SIZE]
                filtered = np.zeros((len(rows), len(columns)), dtype=bool)
                for shapes in layout.world_shapes:
                    shape_rows, shape_columns = shapes[rows], shapes[columns]
                    valid = None
                    if np.any(shape_rows < 0) or np.any(shape_columns < 0):
                        valid = (shape_rows[:, None] >= 0) & (shape_columns[None, :] >= 0)
                        if not np.any(valid):
                            continue
                    world_pairs = np.empty((*filtered.shape, 2), dtype=layout.world_shapes.dtype)
                    world_pairs[:, :, 0] = shape_rows[:, None]
                    world_pairs[:, :, 1] = shape_columns
                    if valid is None:
                        filtered |= model.shape_collision_filter_mask(world_pairs.reshape(-1, 2)).reshape(
                            filtered.shape
                        )
                    else:
                        filtered[valid] |= model.shape_collision_filter_mask(world_pairs[valid])
                row, column = np.nonzero(filtered)
                if len(row):
                    pairs = np.column_stack((rows[row], columns[column]))
                    pairs.sort(axis=1)
                    excluded_chunks.append(pairs)
    if len(excluded_chunks) > 1:
        excluded = np.concatenate(excluded_chunks)
    elif excluded_chunks:
        excluded = excluded_chunks[0]
    else:
        excluded = np.empty((0, 2), dtype=np.int32)
    if len(excluded) > 1:
        excluded = excluded[np.lexsort((excluded[:, 1], excluded[:, 0]))]
    for world, shapes in enumerate(layout.world_shapes):
        for start in range(0, len(excluded), _PAIR_CHUNK_SIZE):
            world_pairs = shapes[excluded[start : start + _PAIR_CHUNK_SIZE]]
            world_pairs = world_pairs[np.all(world_pairs >= 0, axis=1)]
            if len(world_pairs) and not np.all(model.shape_collision_filter_mask(world_pairs)):
                raise ValueError(
                    f"SolverMuJoCo collision filters differ in world {world}; "
                    "native MuJoCo requires shared exclusions for corresponding geom slots."
                )

    masks = compile_newton_collision_groups(slot_groups)
    if (
        masks is not None
        and reserve_flex_bit
        and np.bitwise_or.reduce(masks.collision_type, initial=np.uint32(0)) == np.uint32(0xFFFFFFFF)
    ):
        masks = None
    if masks is None:
        # Group graphs that use every available bit use excludes too.
        contype = (slot_groups != 0).astype(np.uint32)
        affinity = contype.copy()
    else:
        contype, affinity = masks.collision_type, masks.collision_affinity

    owners = layout.body_indices.astype(np.int64, copy=True)
    owners[owners < 0] = -1 - np.flatnonzero(owners < 0)
    by_owner: dict[int, list[int]] = {}
    by_group: dict[int, set[int]] = {}
    for slot, (owner, group) in enumerate(zip(owners, slot_groups, strict=True)):
        if group == 0:
            continue
        by_owner.setdefault(int(owner), []).append(slot)
        by_group.setdefault(int(group), set()).add(int(owner))

    excluded_set = {tuple(map(int, pair)) for pair in excluded}
    owner_pairs: set[tuple[int, int]] = set()

    def add_owners(a: int, b: int):
        if a != b and not (a < 0 and b < 0):
            owner_pairs.add((min(a, b), max(a, b)))

    for a, b in excluded_set:
        if (int(contype[a]) & int(affinity[b])) or (int(contype[b]) & int(affinity[a])):
            add_owners(int(owners[a]), int(owners[b]))
    if masks is None:
        group_keys = sorted(by_group)
        for i, group_a in enumerate(group_keys):
            for group_b in group_keys[i:]:
                if not _group_pair_allowed(group_a, group_b):
                    for owner_a in by_group[group_a]:
                        for owner_b in by_group[group_b]:
                            add_owners(owner_a, owner_b)

    body_filters: list[tuple[int, int]] = []
    static_filters: list[tuple[int, int]] = []
    restored: list[tuple[int, int]] = []
    for owner_a, owner_b in sorted(owner_pairs):
        if owner_a < 0:
            static_filters.append((int(layout.representative_shapes[by_owner[owner_a][0]]), owner_b))
        else:
            body_filters.append((owner_a, owner_b))
        for a in by_owner[owner_a]:
            for b in by_owner[owner_b]:
                if tuple(sorted((a, b))) not in excluded_set and _group_pair_allowed(
                    int(slot_groups[a]), int(slot_groups[b])
                ):
                    restored.append((int(layout.representative_shapes[a]), int(layout.representative_shapes[b])))
    return contype, affinity, body_filters, static_filters, restored
