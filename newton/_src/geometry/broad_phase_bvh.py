# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Refitted shape hierarchy for large, spatially coherent worlds."""

import numpy as np
import warp as wp

from .broad_phase_common import (
    BODY_FLAG_KINEMATIC,
    check_aabb_overlap_moving,
    is_pair_excluded,
    is_shape_pair_same_body_filtered,
    test_world_and_group_pair,
    write_pair,
)
from .flags import ShapeFlags
from .utils import WARP_DETERMINISM_OFF

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})


@wp.kernel
def _seed(
    poses: wp.array[wp.transform],
    local: wp.array[wp.transform],
    bodies: wp.array[int],
    radius: wp.array[float],
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
):
    # Only topology depends on these estimates. Every query uses current bounds.
    i = wp.tid()
    center = wp.transform_get_translation(local[i])
    if bodies[i] >= 0:
        center = wp.transform_point(poses[bodies[i]], center)
    lower[i] = center - wp.vec3(radius[i])
    upper[i] = center + wp.vec3(radius[i])


@wp.kernel
def _update(
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    lo: wp.array[wp.vec3],
    hi: wp.array[wp.vec3],
):
    i = wp.tid()
    a = lower[i]
    b = upper[i]
    if displacement:
        a = wp.min(a, a + displacement[i])
        b = wp.max(b, b + displacement[i])
    lo[i] = a
    hi[i] = b


@wp.func
def _can_query(body: int, flags: wp.array[int], include_kinematic: bool) -> bool:
    if body < 0:
        return False
    return include_kinematic or len(flags) == 0 or flags[body] & BODY_FLAG_KINEMATIC == 0


@wp.kernel
def _query(
    tree: wp.uint64,
    lo: wp.array[wp.vec3],
    hi: wp.array[wp.vec3],
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    groups: wp.array[int],
    worlds: wp.array[int],
    flags: wp.array[int],
    bodies: wp.array[int],
    body_flags: wp.array[int],
    include_static_kinematic_pairs: bool,
    excluded: wp.array[wp.vec2i],
    num_excluded: int,
    exclusion_offsets: wp.array[int],
    pairs: wp.array[wp.vec2i],
    count: wp.array[int],
):
    i = wp.tid()
    if (
        not _can_query(bodies[i], body_flags, include_static_kinematic_pairs)
        or groups[i] == 0
        or flags[i] & int(ShapeFlags.COLLIDE_SHAPES) == 0
    ):
        return
    query = wp.bvh_query_aabb(tree, lo[i], hi[i])
    j = int(0)
    while wp.bvh_query_next(query, j):
        # The lower ID owns each pair unless that endpoint skips traversal.
        if j <= i and _can_query(bodies[j], body_flags, include_static_kinematic_pairs):
            continue
        if flags[j] & int(ShapeFlags.COLLIDE_SHAPES) == 0:
            continue
        if not test_world_and_group_pair(worlds[i], worlds[j], groups[i], groups[j]):
            continue
        if is_shape_pair_same_body_filtered(i, j, bodies):
            continue
        pair = wp.vec2i(wp.min(i, j), wp.max(i, j))
        if num_excluded > 0:
            # Canonical pairs sort by first shape. Widen the search if a
            # replacement list has moved that shape past either boundary.
            low = int(0)
            high = num_excluded
            if exclusion_offsets:
                a = pair[0]
                low = wp.min(exclusion_offsets[a], num_excluded)
                high = wp.min(exclusion_offsets[a + 1], num_excluded)
                if low > 0 and excluded[low - 1][0] >= a:
                    low = 0
                if high < num_excluded and excluded[high][0] <= a:
                    high = num_excluded
            if low < high and is_pair_excluded(pair, excluded[low:high], high - low):
                continue
        if check_aabb_overlap_moving(pair[0], pair[1], lower, upper, 0.0, 0.0, displacement):
            write_pair(pair, pairs, count, len(pairs))


class BroadPhaseBVH:
    """Build once outside graph capture and refit swept bounds before each query."""

    def __init__(self, model):
        self.flags = model.shape_flags
        self.exclusion_offsets = None
        excluded = model.shape_collision_filter_pairs_array()
        if len(excluded):
            offsets = np.searchsorted(excluded[:, 0], np.arange(model.shape_count + 1, dtype=np.int32))
            self.exclusion_offsets = wp.array(offsets, dtype=int, device=model.device)
        self.tree = None
        if model.shape_count:
            lo = wp.empty(model.shape_count, dtype=wp.vec3, device=model.device)
            hi = wp.empty_like(lo)
            wp.launch(
                _seed,
                model.shape_count,
                inputs=[model.body_q, model.shape_transform, model.shape_body, model.shape_collision_radius],
                outputs=[lo, hi],
                device=model.device,
                record_tape=False,
            )
            self.tree = wp.Bvh(lo, hi, constructor="sah")

    def launch(
        self,
        lower,
        upper,
        shape_gap,
        groups,
        worlds,
        num_shapes,
        pairs,
        count,
        *,
        shape_body,
        body_flags,
        include_static_kinematic_pairs,
        device,
        filter_pairs,
        num_filter_pairs,
        skip_count_zero,
        shape_displacement=None,
    ):
        """Query the pipeline's pre-expanded bounds and emit canonical shape pairs."""
        if not skip_count_zero:
            count.zero_()
        if self.tree is None:
            return
        if shape_gap is not None:
            raise ValueError("BVH requires pre-expanded shape bounds")
        lo, hi = self.tree.lowers, self.tree.uppers
        wp.launch(
            _update,
            num_shapes,
            inputs=[lower, upper, shape_displacement],
            outputs=[lo, hi],
            device=device,
            record_tape=False,
        )
        self.tree.refit()
        wp.launch(
            _query,
            num_shapes,
            inputs=[
                self.tree.id,
                lo,
                hi,
                lower,
                upper,
                shape_displacement,
                groups,
                worlds,
                self.flags,
                shape_body,
                body_flags,
                include_static_kinematic_pairs,
                filter_pairs,
                num_filter_pairs,
                self.exclusion_offsets,
            ],
            outputs=[pairs, count],
            device=device,
            record_tape=False,
        )
