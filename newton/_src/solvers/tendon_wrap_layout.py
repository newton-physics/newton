# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Choose the elastic roller resolution from the frictional tension ratio."""

import numpy as np
import warp as wp

from ..sim.tendon import TendonGuideFlags
from .tendon_kernels import (
    _initial_roller_wrap,
    _tendon_segment_attachment_points,
    tendon_body_pose,
    update_tendon_guide_active,
)

MAX_AUTO_WRAP_PIECES = 32


@wp.func
def wrap_resolution(angle: wp.float64, friction: float, log_split_ratio: wp.float64):
    intervals = wp.float64(friction) * wp.max(angle, wp.float64(0.0)) / log_split_ratio
    return 1 + int(wp.ceil(wp.min(intervals, wp.float64(MAX_AUTO_WRAP_PIECES - 1))))


@wp.kernel
def _size_roller_grids(
    body_q: wp.array[wp.transform],
    bodies: wp.array[int],
    kinds: wp.array[int],
    offsets: wp.array[wp.vec3],
    axes: wp.array[wp.vec3],
    radii: wp.array[float],
    sides: wp.array[int],
    turns: wp.array[int],
    friction: wp.array[float],
    log_split_ratio: wp.array[wp.float64],
    active: wp.array[bool],
    cells: wp.array[int],
):
    g = wp.tid()
    if cells[g] >= 0:
        return

    # A bypassed roller has no contact arc yet. Reserve a quarter turn for engagement.
    theta = wp.float64(1.5707963267948966)
    engaged = bool(True)
    if active:
        engaged = active[g]
    if engaged:
        l = g - 1
        r = g + 1
        if active:
            if not active[l]:
                l -= 1
            if not active[r]:
                r += 1
        pl = tendon_body_pose(body_q, bodies[l])
        pg = tendon_body_pose(body_q, bodies[g])
        pr = tendon_body_pose(body_q, bodies[r])
        cl = wp.transform_point(pl, offsets[l])
        cg = wp.transform_point(pg, offsets[g])
        cr = wp.transform_point(pr, offsets[r])
        normal = wp.transform_vector(pg, axes[g])
        a, entry = _tendon_segment_attachment_points(
            cl,
            cg,
            wp.transform_vector(pl, axes[l]),
            normal,
            kinds[l],
            kinds[g],
            radii[l],
            radii[g],
            sides[l],
            sides[g],
            cl,
            cg,
        )
        exit_point, b = _tendon_segment_attachment_points(
            cg,
            cr,
            normal,
            wp.transform_vector(pr, axes[r]),
            kinds[g],
            kinds[r],
            radii[g],
            radii[r],
            sides[g],
            sides[r],
            cg,
            cr,
        )
        angle = _initial_roller_wrap(cg, normal, radii[g], sides[g], turns[g], a, entry, exit_point, b)
        theta = wp.max(angle, wp.float64(0.0))

    # Distribute the capstan log-ratio across the intervals between tension samples.
    cells[g] = wrap_resolution(theta, friction[g], log_split_ratio[g])


def resolve_wrap_split_count(model, flags):
    """Resolve omitted frictional roller counts once in the authored initial pose."""
    active = None
    dynamic = (np.asarray(flags, dtype=np.int32) & int(TendonGuideFlags.DYNAMIC)) != 0
    if np.any(dynamic):
        active = wp.array(~dynamic, dtype=bool, device=model.device)
        initial_angle = wp.zeros(model.tendon_guide_count, dtype=wp.float64, device=model.device)
        wp.launch(
            update_tendon_guide_active,
            dim=model.tendon_count,
            inputs=[
                model.body_q,
                model.tendon_start,
                model.tendon_guide_body,
                model.tendon_guide_type,
                model.tendon_guide_flags,
                model.tendon_guide_radius,
                model.tendon_guide_orientation,
                model.tendon_guide_offset,
                model.tendon_guide_axis,
                0.0,
                model.tendon_guide_initial_turns,
                active,
                initial_angle,
                None,
                None,
                1,
            ],
            outputs=[active],
            device=model.device,
        )
    wp.launch(
        _size_roller_grids,
        dim=model.tendon_guide_count,
        inputs=[
            model.body_q,
            model.tendon_guide_body,
            model.tendon_guide_type,
            model.tendon_guide_offset,
            model.tendon_guide_axis,
            model.tendon_guide_radius,
            model.tendon_guide_orientation,
            model.tendon_guide_initial_turns,
            model.tendon_guide_mu,
            model._tendon_wrap_log_split_ratio,
            active,
        ],
        outputs=[model.tendon_guide_wrap_split_count],
        device=model.device,
    )
    return model.tendon_guide_wrap_split_count.numpy()
