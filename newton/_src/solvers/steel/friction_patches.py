# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Solver-owned friction regions, independent of collision contact identities.

Normal contacts are never reduced here. Each compatible region selects up to two
friction locations that share the region's total normal impulse.
Locations sit at the footprint's axial extremes along its principal axis, with
the transverse offset and height of the members near each end, avoiding a
diagonal friction couple on symmetric narrow footprints. Isotropic footprints
retain a canonical farthest pair because they have no unique axis; a pair off the
centroid (three contacts on a cylinder's rim) moves onto the line through it.

For a body held by contacts alone (no joint other than a free joint) whose only
support is one region of static geometry, with a friction budget, the shares
follow the region's center of pressure, the point where its normal resultant
acts, estimated as the projection of the body's center of mass. The estimate
neglects the load transfer of friction acting below the center of mass (about mu h at
saturation, h its height).
They split the budget by the lever rule along the span, clamped to [0, 1], and
the locations move across the span onto the estimate, so a pure slide's
friction resultant acts there instead of at the locations' midpoint. Loads
centered within ``_SHARE_TOLERANCE`` keep equal shares and unmoved locations,
and so does a center of mass outside the members' extent along and across the
span. Articulation links and rod segments (whose joints carry load), bodies in
contact with another moving body (grasps, stacks, a plate partly on a moving
support) and bodies on two or more static regions (a plate across two tables,
where the center of mass locates only their combined resultant) have no such
estimate and keep equal shares. Neither the centering nor the move applies when
the two anchors' sampled surface velocities differ (a turning surface): the rows
read those samples at the contacts.

Each location bounds its tangential impulse by a disk of its share of the
region's Coulomb budget, so the region's limit surface is the sum of two disks.
A pure slide holds mu N in any direction. With equal shares a pure twist about
the centroid holds mu N d, d half the span between the locations, which is the
twist of all the load at the footprint's extremes: 1.5 (disk with anchors on a
diameter; about 1.30 for a cylinder's three rim contacts on a plane), 1.85 (square),
1.69 (2:1 plate) to 1.98 (10:1 bar) times that of uniform pressure; unequal
shares hold 2 mu N d times the smaller share. Combined slide and twist is an
ellipse along the span and a diamond across it.

In a region that touches, only members separated by at most ``_TOUCH_TOLERANCE``
times the smaller body's radius are friction locations, so a separated member
never carries the region's pooled load. A region that is only speculatively in
contact keeps the members within that tolerance of its nearest one.
Regions require matching friction materials, nearly aligned normals, nearby
contact planes, and connected shape bounding spheres on each body. The latter
is a conservative test across convex seams, not an exact surface-connectivity
query. Length tolerances scale with the smaller body's bounding radius; angular
tolerance is about six degrees. Normals remain individual unilateral rows.

Tangential displacement and impulses persist across frames; friction locations
follow the current contact region. Displacement accumulates incremental rigid
motion at those locations, using the pose increment's SE(3) logarithm rather
than a rotating material point's chord. Saved poses also capture externally
imposed motion and position-only solver passes. Pair identity and geometric
compatibility correlate history without a collision matcher or shape-type rules.
Unloaded regions and saturated friction with opposing slip release history;
saturation alone does not. All matching tolerances are internal so correction
strength is the only new user control.

Sorting body pairs makes construction local to a pair and preserves CUDA graph
capture: all buffers and the radix-sort workspace have fixed capacity.
"""

import numpy as np
import warp as wp

from ...core.reset import reset_world_selected
from ...math.spatial import velocity_at_point
from ...sim.enums import FRICTION_ROLLING_BIT, FRICTION_TORSIONAL_BIT, JointType, ShapeFrictionMode
from ..solver import contact_friction_mode
from .friction import contact_tangent_basis

# Steel orders its own order-dependent atomics; Warp's deterministic lowering would overflow on its loops.
# Every Steel kernel module sets this option.
WARP_DETERMINISM_OFF = {"deterministic": wp.DeterministicMode.NOT_GUARANTEED}
wp.set_module_options(WARP_DETERMINISM_OFF)


@wp.struct
class FrictionPatches:
    """Per-contact view consumed by the existing contact row builders."""

    enabled: int
    weight: wp.array[float]
    # Share of the region's Coulomb budget per anchor: the lever rule at the region's center of pressure.
    share: wp.array[float]
    next_contact: wp.array[int]
    point_a: wp.array[wp.vec3]
    point_b: wp.array[wp.vec3]
    phi: wp.array[wp.vec2]


@wp.struct
class _PatchFrame:
    keys: wp.array[wp.int64]
    indices: wp.array[int]
    center: wp.array[wp.vec3]
    normal: wp.array[wp.vec3]
    displacement: wp.array[wp.vec3]
    mu: wp.array[wp.vec2]
    # Gated free-rigid (torsional, rolling) pair coefficients [m]; zero unless angular rows are enabled.
    angular: wp.array[wp.vec2]
    radius: wp.array[float]
    body_a: wp.array[int]
    body_b: wp.array[int]
    shape_a: wp.array[int]
    shape_b: wp.array[int]
    flipped: wp.array[int]
    owner: wp.array[int]
    anchor_a: wp.array[wp.vec3]
    anchor_b: wp.array[wp.vec3]
    surface_a: wp.array[wp.vec3]
    surface_b: wp.array[wp.vec3]
    valid: wp.array[int]
    used: wp.array[int]
    source: wp.array[int]
    eligible: wp.array[int]
    # Scratch indices: patch members in the current frame, valid anchors in the previous frame.
    members: wp.array[int]
    # Per region, by seed (written by the device flood pass): first friction location,
    # end of its member list, the member farthest from the first and that squared distance.
    first: wp.array[int]
    region_stop: wp.array[int]
    second: wp.array[int]
    separation: wp.array[float]
    support_gap_limit: wp.array[float]
    gap: wp.array[float]
    tangent_impulse: wp.array[wp.vec3]
    # Per sorted pair start: nonzero when a frozen pair's contacts differ from the previous frame's.
    carry_failed: wp.array[int]


@wp.func
def _world_point(q: wp.array[wp.transform], body: int, point: wp.vec3):
    result = point
    if body >= 0:
        result = wp.transform_point(q[body], point)
    return result


@wp.func
def _local_point(q: wp.array[wp.transform], body: int, point: wp.vec3):
    result = point
    if body >= 0:
        result = wp.transform_point(wp.transform_inverse(q[body]), point)
    return result


@wp.func
def free_rigid_angular_friction_coefficients(
    shape_a: int,
    shape_b: int,
    shape_material_friction_mode: wp.array[wp.int32],
    free_rigid_mu_torsional: wp.array[float],
    free_rigid_mu_rolling: wp.array[float],
):
    """Return a free-rigid pair's torsional and rolling coefficients [m], as either shape's friction mode enables them.

    Each enabled coefficient is the larger of the two shapes' values; a disabled one is zero.
    """
    mode = contact_friction_mode(shape_material_friction_mode, shape_a, shape_b)
    torsional = float(0.0)
    rolling = float(0.0)
    if (mode & (FRICTION_TORSIONAL_BIT | FRICTION_ROLLING_BIT)) != 0:
        if shape_a >= 0:
            torsional = wp.max(torsional, free_rigid_mu_torsional[shape_a])
            rolling = wp.max(rolling, free_rigid_mu_rolling[shape_a])
        if shape_b >= 0:
            torsional = wp.max(torsional, free_rigid_mu_torsional[shape_b])
            rolling = wp.max(rolling, free_rigid_mu_rolling[shape_b])
    if (mode & FRICTION_TORSIONAL_BIT) == 0:
        torsional = 0.0
    if (mode & FRICTION_ROLLING_BIT) == 0:
        rolling = 0.0
    return torsional, rolling


@wp.kernel(enable_backward=False)
def _prepare(
    count: wp.array[int],
    shape0: wp.array[int],
    shape1: wp.array[int],
    point0: wp.array[wp.vec3],
    point1: wp.array[wp.vec3],
    normal: wp.array[wp.vec3],
    margin0: wp.array[float],
    margin1: wp.array[float],
    shape_body: wp.array[int],
    shape_mu: wp.array[float],
    shape_material_friction_mode: wp.array[wp.int32],
    shape_gap: wp.array[float],
    body_radius: wp.array[float],
    q: wp.array[wp.transform],
    contact_gap_limit: float,
    friction_gap_limit: float,
    angular_enabled: int,
    shape_mu_torsional: wp.array[float],
    shape_mu_rolling: wp.array[float],
    free_rigid_route_body: wp.array[wp.int32],
    recovery_phi: wp.array[float],
    frame: _PatchFrame,
    patches: FrictionPatches,
):
    c = wp.tid()
    frame.indices[c] = c
    frame.keys[c] = wp.int64(0x7FFFFFFFFFFFFFFF)
    frame.owner[c] = -1
    frame.valid[c] = 0
    frame.used[c] = 0
    frame.source[c] = -1
    frame.eligible[c] = 0
    frame.tangent_impulse[c] = wp.vec3(0.0)
    frame.carry_failed[c] = 0
    patches.weight[c] = 0.0
    patches.next_contact[c] = -1
    patches.phi[c] = wp.vec2(0.0)
    if count[0] > shape0.shape[0] or c >= count[0] or c >= shape0.shape[0]:
        return
    if recovery_phi and wp.isinf(recovery_phi[c]):
        return
    sa = shape0[c]
    sb = shape1[c]
    a = int(-1)
    b = int(-1)
    if sa >= 0:
        a = shape_body[sa]
    if sb >= 0:
        b = shape_body[sb]
    ka = a + 1
    kb = b + 1
    if a < 0:
        ka = q.shape[0] + (sa if sa >= 0 else shape_body.shape[0]) + 1
    if b < 0:
        kb = q.shape[0] + (sb if sb >= 0 else shape_body.shape[0]) + 1
    n = -normal[c]
    pa = _world_point(q, a, point0[c]) - margin0[c] * n
    pb = _world_point(q, b, point1[c]) + margin1[c] * n
    # Float64 accumulation keeps the gap identical on every device, so grouping does not depend on FMA contraction.
    gap = float(wp.dot(wp.vec3d(n), wp.vec3d(pa - pb)))
    support_gap_limit = float(0.0)
    if sa >= 0:
        support_gap_limit += shape_gap[sa]
    if sb >= 0:
        support_gap_limit += shape_gap[sb]
    support_gap_limit = wp.min(support_gap_limit, contact_gap_limit)
    eligible = gap <= contact_gap_limit and gap <= friction_gap_limit
    # Friction-only filters suppress rows without ending contact support;
    # filtered regions must still be able to carry their anchor history.
    frame.support_gap_limit[c] = wp.max(support_gap_limit, 0.0)
    frame.eligible[c] = int(eligible)
    frame.gap[c] = gap
    flip = int(ka > kb)
    if flip != 0:
        t = a
        a = b
        b = t
        t = ka
        ka = kb
        kb = t
        t = sa
        sa = sb
        sb = t
        n = -n
    frame.keys[c] = (wp.int64(ka) << wp.int64(32)) | wp.int64(kb)
    frame.body_a[c] = a
    frame.body_b[c] = b
    frame.shape_a[c] = sa
    frame.shape_b[c] = sb
    frame.flipped[c] = flip
    frame.surface_a[c] = _local_point(q, a, pb if flip != 0 else pa)
    frame.surface_b[c] = _local_point(q, b, pa if flip != 0 else pb)
    frame.center[c] = 0.5 * (pa + pb)
    frame.normal[c] = n
    mu_a = float(0.0)
    mu_b = float(0.0)
    if sa >= 0:
        mu_a = shape_mu[sa]
    if sb >= 0:
        mu_b = shape_mu[sb]
    if contact_friction_mode(shape_material_friction_mode, sa, sb) == int(ShapeFrictionMode.NONE):
        mu_a = 0.0
        mu_b = 0.0
    frame.mu[c] = wp.vec2(mu_a, mu_b)
    # One patch carries one set of angular rows, so its free-rigid contacts must share the angular coefficients.
    # Contacts that cannot take the free-rigid route keep a zero key and group as without angular rows.
    angular = wp.vec2(0.0)
    free_rigid_route = angular_enabled != 0
    if free_rigid_route and a >= 0:
        free_rigid_route = free_rigid_route_body[a] != 0
    if free_rigid_route and b >= 0:
        free_rigid_route = free_rigid_route_body[b] != 0
    if free_rigid_route:
        torsional, rolling = free_rigid_angular_friction_coefficients(
            sa, sb, shape_material_friction_mode, shape_mu_torsional, shape_mu_rolling
        )
        angular = wp.vec2(torsional, rolling)
    frame.angular[c] = angular
    r = float(1.0e10)
    if a >= 0:
        r = wp.min(r, body_radius[a])
    if b >= 0:
        r = wp.min(r, body_radius[b])
    frame.radius[c] = wp.max(r, 1.0e-4)


@wp.func
def _compatible(frame: _PatchFrame, seed: int, c: int):
    d = frame.center[c] - frame.center[seed]
    r = frame.radius[seed]
    # Float64 keeps the band test identical on every device; the products of float32 values are exact.
    dn = wp.dot(wp.vec3d(d), wp.vec3d(frame.normal[seed]))
    dg = wp.float64(0.5) * (wp.float64(frame.gap[c]) - wp.float64(frame.gap[seed]))
    return (
        wp.dot(frame.normal[seed], frame.normal[c]) >= 0.995
        and frame.mu[seed][0] == frame.mu[c][0]
        and frame.mu[seed][1] == frame.mu[c][1]
        and frame.angular[seed][0] == frame.angular[c][0]
        and frame.angular[seed][1] == frame.angular[c][1]
        and wp.min(wp.abs(dn + dg), wp.abs(dn - dg)) <= wp.float64(0.02 * r)
        and wp.length_sq(d) <= 4.0 * r * r
    )


@wp.func
def _precedes(position: wp.vec3, other: wp.vec3):
    """Lexicographic order of contact centers, which picks a region's first friction location."""
    return position[0] < other[0] or (
        position[0] == other[0] and (position[1] < other[1] or (position[1] == other[1] and position[2] < other[2]))
    )


@wp.func
def _shapes_adjacent(a: int, b: int, transforms: wp.array[wp.transform], radii: wp.array[float]):
    if a == b:
        return True
    if a < 0 or b < 0:
        return False
    radius = radii[a] + radii[b]
    delta = wp.transform_get_translation(transforms[a]) - wp.transform_get_translation(transforms[b])
    return wp.length_sq(delta) <= (1.0 + 1.0e-5) * radius * radius


@wp.func
def _geometry_adjacent(sa: int, sb: int, ta: int, tb: int, transforms: wp.array[wp.transform], radii: wp.array[float]):
    """Conservative adjacency in each body's local frame, including convex seams."""
    return _shapes_adjacent(sa, ta, transforms, radii) and _shapes_adjacent(sb, tb, transforms, radii)


@wp.func
def _pose_motion(q: wp.array[wp.transform], previous_q: wp.array[wp.transform], body: int, point: wp.vec3):
    """Evaluate the rigid pose increment's SE(3) logarithm at a world point.

    The midpoint form avoids subtracting large world-origin moments. It is
    exact for a constant screw motion: a fixed pivot has zero displacement,
    and rolling does not mistake a material point's chord for tangential slip.
    """
    motion = wp.vec3(0.0)
    if body >= 0:
        current = q[body]
        previous = previous_q[body]
        x0 = wp.transform_get_translation(previous)
        x1 = wp.transform_get_translation(current)
        r0 = wp.transform_get_rotation(previous)
        r1 = wp.transform_get_rotation(current)
        # An unchanged pose has no motion. The quaternion product below is not exactly the
        # identity in float32 (fused multiply-adds), and its residual times the lever arm
        # would accumulate into the anchor displacement of a resting body every step.
        if x0 == x1 and r0[0] == r1[0] and r0[1] == r1[1] and r0[2] == r1[2] and r0[3] == r1[3]:
            return motion
        rotation = r1 * wp.quat_inverse(r0)
        if rotation[3] < 0.0:
            rotation = -rotation
        vector = wp.vec3(rotation[0], rotation[1], rotation[2])
        sine = wp.length(vector)
        angular = 2.0 * vector
        translation = x1 - x0
        linear = translation
        if sine > 1.0e-6:
            half_angle = wp.atan2(sine, rotation[3])
            axis = vector / sine
            angular = (2.0 * half_angle) * axis
            scale = half_angle * rotation[3] / sine
            linear = scale * translation + (1.0 - scale) * wp.dot(axis, translation) * axis
        motion = linear + wp.cross(angular, point - 0.5 * (x0 + x1))
    return motion


@wp.func
def _carried_displacement(q: wp.array[wp.transform], prev: _PatchFrame, p: int, normal: wp.vec3):
    """Rotate stored spring displacement into the current tangent plane."""
    a = prev.body_a[p]
    error = prev.displacement[p]
    old_normal = prev.normal[p]
    if a >= 0:
        error = wp.transform_vector(q[a], error)
        old_normal = wp.transform_vector(q[a], old_normal)
    # Parallel transport preserves spring length when the tangent plane turns;
    # projection alone would dissipate history on every small rocking motion.
    cosine = wp.dot(old_normal, normal)
    if cosine > 0.0:
        axis = wp.cross(old_normal, normal)
        cross_error = wp.cross(axis, error)
        error += cross_error + wp.cross(axis, cross_error) / (1.0 + cosine)
    return error


_FLOOD_CUDA = """
#if defined(__CUDA_ARCH__)
    const int lane = threadIdx.x & 31;
    const unsigned full = 0xffffffffu;
    // Raise separation to the warp's largest distance if it is larger; the earliest lane wins ties.
    const auto farthest = [&](float distance, int c, float& separation, int& second) {
        float best = distance;
        int best_lane = lane;
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other = __shfl_down_sync(full, best, offset);
            const int other_lane = __shfl_down_sync(full, best_lane, offset);
            if (other > best || (other == best && other_lane < best_lane)) {
                best = other;
                best_lane = other_lane;
            }
        }
        best = __shfl_sync(full, best, 0);
        const int winner = __shfl_sync(full, c, __shfl_sync(full, best_lane, 0));
        if (best > separation) {
            separation = best;
            second = winner;
        }
    };
    int end = count.data[0];
    if (end > capacity) end = capacity;
    const int n_pairs = min(pair_count.data[0], pair_list.shape[0]);
    for (int pair = tile; pair < n_pairs; pair += n_tiles) {
    const int start = pair_list.data[pair];
    const wp::int64 key = keys.data[start];
    int stop = start + 1;
    while (stop < end && keys.data[stop] == key) ++stop;
    int remaining = stop - start;
    int member_stop = start;
    for (int index = start; index < stop; ++index) {
        const int seed = indices.data[index];
        __syncwarp();
        if (owner.data[seed] >= 0) continue;
        __syncwarp();
        if (lane == 0) owner.data[seed] = seed;
        remaining -= 1;
        int tail = seed;
        int first = (eligible.data[seed] != 0) ? seed : -1;
        float nearest = (first >= 0) ? gap.data[seed] : 1.0e30f;
        const wp::vec3 seed_center = center.data[seed];
        wp::vec3 first_center = seed_center;
        const wp::vec3 seed_normal = normal.data[seed];
        const wp::vec2 seed_mu = mu.data[seed];
        const wp::vec2 seed_angular = angular.data[seed];
        const float seed_gap = gap.data[seed];
        const float r = radius.data[seed];
        int cursor = seed;
        int expanded_a = -2, expanded_b = -2;
        while (cursor >= 0 && remaining > 0) {
            const int sa = shape_a.data[cursor];
            const int sb = shape_b.data[cursor];
            if (sa != expanded_a || sb != expanded_b) {
                // The candidates' tests are independent: only an accepted contact changes
                // its own owner, so lanes test 32 of them at once and lane order applies
                // the accepted ones exactly as the serial scan would.
                for (int base = index + 1; base < stop; base += 32) {
                    const int j = base + lane;
                    int c = -1;
                    bool accept = false;
                    int usable = 0;
                    float candidate_gap = 0.0f;
                    wp::vec3 position(0.0f);
                    if (j < stop) {
                        c = indices.data[j];
                        if (owner.data[c] < 0) {
                            position = center.data[c];
                            const wp::vec3 d = wp::sub(position, seed_center);
                            const wp::vec2 cmu = mu.data[c];
                            const wp::vec2 cangular = angular.data[c];
                            const double dn = double(d[0]) * double(seed_normal[0]) + double(d[1]) * double(seed_normal[1])
                                + double(d[2]) * double(seed_normal[2]);
                            const double dg = 0.5 * (double(gap.data[c]) - double(seed_gap));
                            const bool compatible = wp::dot(seed_normal, normal.data[c]) >= 0.995f
                                && seed_mu[0] == cmu[0] && seed_mu[1] == cmu[1]
                                && seed_angular[0] == cangular[0] && seed_angular[1] == cangular[1]
                                && fmin(fabs(dn + dg), fabs(dn - dg)) <= double(0.02f * r)
                                && wp::length_sq(d) <= 4.0f * r * r;
                            if (compatible && shapes_adjacent(sa, shape_a.data[c]) && shapes_adjacent(sb, shape_b.data[c])) {
                                accept = true;
                                usable = eligible.data[c];
                                candidate_gap = gap.data[c];
                            }
                        }
                    }
                    // Each lane loaded its own candidate; the loop below only shuffles registers.
                    unsigned ballot = __ballot_sync(full, accept);
                    while (ballot) {
                        const int l = __ffs(ballot) - 1;
                        ballot &= ballot - 1u;
                        const int cc = __shfl_sync(full, c, l);
                        if (lane == 0) {
                            owner.data[cc] = seed;
                            next_contact.data[tail] = cc;
                        }
                        tail = cc;
                        remaining -= 1;
                        const wp::vec3 p(__shfl_sync(full, position[0], l), __shfl_sync(full, position[1], l),
                                         __shfl_sync(full, position[2], l));
                        const float g = __shfl_sync(full, candidate_gap, l);
                        if (__shfl_sync(full, usable, l) != 0) {
                            nearest = fminf(nearest, g);
                            if (first < 0 || precedes(p, first_center)) {
                                first = cc;
                                first_center = p;
                            }
                        }
                    }
                }
                expanded_a = sa;
                expanded_b = sb;
            }
            __syncwarp();
            cursor = next_contact.data[cursor];
        }
        // Members in sorted order with the member farthest from the first location,
        // as _build collects them: the same independent test, applied in lane order.
        // Members separated beyond the touching gate lose eligibility, as in _build.
        __syncwarp();
        const bool carry_only = first < 0;
        const float gate = fmaxf(nearest, 0.0f) + touch_tolerance * r;
        const bool relocate = !carry_only && gap.data[first] > gate;
        if (relocate) first = -1;
        const int member_start = member_stop;
        const wp::vec3 anchor_center = carry_only ? seed_center : first_center;
        int second = carry_only ? seed : first;
        float separation = 0.0f;
        for (int base = index; base < stop; base += 32) {
            const int j = base + lane;
            const int c = (j < stop) ? indices.data[j] : -1;
            const bool member = c >= 0 && owner.data[c] == seed;
            const unsigned ballot = __ballot_sync(full, member);
            bool usable = false;
            float distance = -1.0f;
            wp::vec3 position(0.0f);
            if (member) {
                members.data[member_stop + __popc(ballot & ((1u << lane) - 1u))] = c;
                usable = eligible.data[c] != 0;
                if (usable && !carry_only && gap.data[c] > gate) {
                    usable = false;
                    eligible.data[c] = 0;
                }
                position = center.data[c];
                if (!relocate && (carry_only || usable)) {
                    const float d = wp::length_sq(wp::sub(position, anchor_center));
                    if (d >= 0.0f) distance = d;
                }
            }
            member_stop += __popc(ballot);
            if (relocate) {
                unsigned candidates = __ballot_sync(full, usable);
                while (candidates) {
                    const int l = __ffs(candidates) - 1;
                    candidates &= candidates - 1u;
                    const wp::vec3 p(__shfl_sync(full, position[0], l), __shfl_sync(full, position[1], l),
                                     __shfl_sync(full, position[2], l));
                    const int cc = __shfl_sync(full, c, l);
                    if (first < 0 || precedes(p, first_center)) {
                        first = cc;
                        first_center = p;
                    }
                }
            } else {
                farthest(distance, c, separation, second);
            }
        }
        if (relocate) {
            // The lowest member lay beyond the gate: measure from the new first location.
            __syncwarp();
            second = first;
            for (int base = member_start; base < member_stop; base += 32) {
                const int k = base + lane;
                const int c = (k < member_stop) ? members.data[k] : -1;
                float distance = -1.0f;
                if (c >= 0 && eligible.data[c] != 0) {
                    const float d = wp::length_sq(wp::sub(center.data[c], first_center));
                    if (d >= 0.0f) distance = d;
                }
                farthest(distance, c, separation, second);
            }
        }
        if (lane == 0) {
            next_contact.data[tail] = seed;
            first_location.data[seed] = first;
            region_stop.data[seed] = member_stop;
            region_second.data[seed] = second;
            region_separation.data[seed] = separation;
        }
    }
    }
#endif
"""
_FLOOD_CUDA = _FLOOD_CUDA.replace(
    "#if defined(__CUDA_ARCH__)",
    """#if defined(__CUDA_ARCH__)
    const auto shapes_adjacent = [&](int a, int b) {
        if (a == b) return true;
        if (a < 0 || b < 0) return false;
        const float rad = shape_radius.data[a] + shape_radius.data[b];
        const wp::vec3 delta = wp::sub(
            wp::transform_get_translation(shape_transform.data[a]), wp::transform_get_translation(shape_transform.data[b]));
        return wp::length_sq(delta) <= (1.0f + 1.0e-5f) * rad * rad;
    };
    const auto precedes = [](const wp::vec3& p, const wp::vec3& p0) {
        return p[0] < p0[0] || (p[0] == p0[0] && (p[1] < p0[1] || (p[1] == p0[1] && p[2] < p0[2])));
    };""",
    1,
)


@wp.func_native(_FLOOD_CUDA)
def _flood_native(
    tile: int,
    n_tiles: int,
    capacity: int,
    pair_list: wp.array[int],
    pair_count: wp.array[int],
    count: wp.array[int],
    keys: wp.array[wp.int64],
    indices: wp.array[int],
    owner: wp.array[int],
    eligible: wp.array[int],
    gap: wp.array[float],
    touch_tolerance: float,
    center: wp.array[wp.vec3],
    normal: wp.array[wp.vec3],
    mu: wp.array[wp.vec2],
    angular: wp.array[wp.vec2],
    radius: wp.array[float],
    shape_a: wp.array[int],
    shape_b: wp.array[int],
    shape_transform: wp.array[wp.transform],
    shape_radius: wp.array[float],
    next_contact: wp.array[int],
    first_location: wp.array[int],
    members: wp.array[int],
    region_stop: wp.array[int],
    region_second: wp.array[int],
    region_separation: wp.array[float],
): ...


_FLOOD_MIN_CONTACTS = 32
"""Body pairs with more contacts than this grow their regions on a warp; smaller pairs in ``_build``."""

_TOUCH_TOLERANCE = wp.constant(0.01)
"""Fraction of the smaller body's radius by which a contact may be separated and still count as touching."""

_SUPPORT_EDGE_FRACTION = wp.constant(0.05)
"""Fraction of a footprint's principal extent that groups members into each end's support edge.

An empirical endpoint band: it sets which members give an anchor its transverse offset and height, while the axial
position always comes from the footprint's extreme."""

_SHARE_TOLERANCE = wp.constant(1.0e-3)
"""Offset of a region's center of pressure from its anchors' midpoint, as a fraction of their span, below which the two
anchors keep equal shares of the region's Coulomb budget."""

_CENTERING_TOLERANCE = wp.constant(1.0e-4)
"""Offset of an isotropic footprint's farthest pair from the centroid, relative to the region radius, beyond which its
anchors are moved onto the line through the centroid."""

_SURFACE_VELOCITY_TOLERANCE = wp.constant(1.0e-4)
"""Tangential difference of two anchors' sampled surface velocities, relative to the faster sample, beyond which the
anchors stay on their contacts."""


@wp.kernel(enable_backward=False)
def _list_flood_pairs(
    capacity: int,
    count: wp.array[int],
    keys: wp.array[wp.int64],
    min_contacts: int,
    frozen_bodies: wp.array[int],
    frame: _PatchFrame,
    pair_list: wp.array[int],
    pair_count: wp.array[int],
):
    """List the sorted body pairs with more than ``min_contacts`` contacts for :func:`_flood_regions`."""
    start = wp.tid()
    end = wp.min(count[0], capacity)
    if start >= end or (start > 0 and keys[start - 1] == keys[start]):
        return
    key = keys[start]
    if key == wp.int64(0x7FFFFFFFFFFFFFFF):
        return
    if start + min_contacts >= end or keys[start + min_contacts] != key:
        return
    # Frozen pairs carry their history in :func:`_carry_frozen_pairs` and flood only if the carry fails.
    if _pair_frozen(frozen_bodies, frame, start) and frame.carry_failed[start] == 0:
        return
    index = wp.atomic_add(pair_count, 0, 1)
    if index < pair_list.shape[0]:
        pair_list[index] = start


@wp.kernel(enable_backward=False)
def _flood_regions(
    n_tiles: int,
    capacity: int,
    pair_list: wp.array[int],
    pair_count: wp.array[int],
    count: wp.array[int],
    shape_transform: wp.array[wp.transform],
    shape_radius: wp.array[float],
    frame: _PatchFrame,
    patches: FrictionPatches,
):
    """Grow the listed body pairs' friction regions exactly as ``_build`` would, one warp each.

    ``_build`` grows a pair's regions on one thread, testing every later contact of the
    pair for each new convex piece of a region, which is quadratic in the pair's contact
    count and runs serially for the largest pair. The tests for one scan are independent,
    so the warp evaluates them 32 at a time and applies the accepted contacts in scan
    order: owners, region links and each region's first friction location match the
    serial flood exactly. The same holds for each region's member list, collected right
    after its flood. A fixed grid of warps strides over the pairs listed by
    :func:`_list_flood_pairs`, so the launch does not scale with contact capacity.
    CUDA only; ``_build`` floods the other pairs, and all pairs on the CPU.
    """
    tile, _lane = wp.tid()
    _flood_native(
        tile,
        n_tiles,
        capacity,
        pair_list,
        pair_count,
        count,
        frame.keys,
        frame.indices,
        frame.owner,
        frame.eligible,
        frame.gap,
        _TOUCH_TOLERANCE,
        frame.center,
        frame.normal,
        frame.mu,
        frame.angular,
        frame.radius,
        frame.shape_a,
        frame.shape_b,
        shape_transform,
        shape_radius,
        patches.next_contact,
        frame.first,
        frame.members,
        frame.region_stop,
        frame.second,
        frame.separation,
    )


@wp.kernel(enable_backward=False)
def _count_static_supports(
    count: wp.array[int],
    split_bodies: wp.array[int],
    frame: _PatchFrame,
    support_count: wp.array[int],
):
    """Count, per contact-held body, its sorted pairs with static geometry that hold an eligible contact.

    A pair with another body that holds one counts two for each split body in it, so that body keeps equal shares.
    """
    start = wp.tid()
    end = wp.min(count[0], frame.center.shape[0])
    if start >= end or (start > 0 and frame.keys[start - 1] == frame.keys[start]):
        return
    key = frame.keys[start]
    if key == wp.int64(0x7FFFFFFFFFFFFFFF):
        return
    body_a = frame.body_a[frame.indices[start]]
    body_b = frame.body_b[frame.indices[start]]
    a_counts = body_a >= 0 and body_a < split_bodies.shape[0] and split_bodies[body_a] != 0
    b_counts = body_b >= 0 and body_b < split_bodies.shape[0] and split_bodies[body_b] != 0
    if not a_counts and not b_counts:
        return
    weight = 1
    if body_a >= 0 and body_b >= 0:
        weight = 2
    for j in range(start, end):
        if frame.keys[j] != key:
            return
        if frame.eligible[frame.indices[j]] != 0:
            if a_counts:
                wp.atomic_add(support_count, body_a, weight)
            if b_counts:
                wp.atomic_add(support_count, body_b, weight)
            return


# Capped at the register count of the single-path kernel: the device-flood branch
# otherwise raises it from 96 to 120, and the lost occupancy costs more than the
# branch saves when a batch of small worlds floods every pair here.
@wp.kernel(enable_backward=False, cuda_max_registers=96)
def _build(
    count: wp.array[int],
    q: wp.array[wp.transform],
    previous_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    split_bodies: wp.array[int],
    static_supports: wp.array[int],
    shape_transform: wp.array[wp.transform],
    shape_radius: wp.array[float],
    frozen_bodies: wp.array[int],
    frame: _PatchFrame,
    prev: _PatchFrame,
    patches: FrictionPatches,
    flooded: int,
    contact_surface_velocity: wp.array[wp.vec3],
    dt: float,
):
    """One thread per sorted body pair; writes disjoint current/previous records.

    Frozen pairs carried by :func:`_carry_frozen_pairs` are skipped.

    With ``flooded``, pairs with more than ``_FLOOD_MIN_CONTACTS`` contacts, including frozen pairs whose carry
    failed, were grown by :func:`_flood_regions`; their seeds own themselves and each region's first location,
    member range and farthest member are stored. Other pairs flood here.
    """
    start = wp.tid()
    end = wp.min(count[0], frame.center.shape[0])
    if start >= end or (start > 0 and frame.keys[start - 1] == frame.keys[start]):
        return
    key = frame.keys[start]
    if key == wp.int64(0x7FFFFFFFFFFFFFFF):
        return
    if _pair_frozen(frozen_bodies, frame, start) and frame.carry_failed[start] == 0:
        return
    stop = start + 1
    while stop < end and frame.keys[stop] == key:
        stop += 1

    # Binary search the previous pair, avoiding a scan over other worlds/pairs.
    lo = int(0)
    hi = prev.center.shape[0]
    while lo < hi:
        mid = (lo + hi) // 2
        if prev.keys[mid] < key:
            lo = mid + 1
        else:
            hi = mid
    prev_start = lo
    prev_stop = lo
    # Index valid history once per pair rather than rescanning all old contacts
    # for every new friction location. Keep sorted order for matching ties.
    prev_anchor_stop = prev_start
    while prev_stop < prev.center.shape[0] and prev.keys[prev_stop] == key:
        p = prev.indices[prev_stop]
        prev.used[p] = 0
        if prev.valid[p] != 0:
            prev.members[prev_anchor_stop] = p
            prev_anchor_stop += 1
        prev_stop += 1

    member_stop = start
    remaining = stop - start
    pair_flooded = int(0)
    if flooded != 0 and remaining > _FLOOD_MIN_CONTACTS:
        pair_flooded = 1
    for index in range(start, stop):
        seed = frame.indices[index]
        first = int(-1)
        if pair_flooded != 0:
            if frame.owner[seed] != seed:
                continue
            first = frame.first[seed]
        else:
            if frame.owner[seed] >= 0:
                continue
            frame.owner[seed] = seed
            remaining -= 1
            tail = seed
            if frame.eligible[seed] != 0:
                first = seed
            cursor = seed
            expanded_a = int(-2)
            expanded_b = int(-2)
            # Flood through adjacent convex pieces. The queue is the contact list
            # itself; no allocation, atomics, or fixed patch-count limit is needed.
            while cursor >= 0 and remaining > 0:
                sa = frame.shape_a[cursor]
                sb = frame.shape_b[cursor]
                if sa != expanded_a or sb != expanded_b:
                    for j in range(index + 1, stop):
                        c = frame.indices[j]
                        if frame.owner[c] < 0 and _compatible(frame, seed, c):
                            if _geometry_adjacent(
                                sa, sb, frame.shape_a[c], frame.shape_b[c], shape_transform, shape_radius
                            ):
                                frame.owner[c] = seed
                                remaining -= 1
                                patches.next_contact[tail] = c
                                tail = c
                                if frame.eligible[c] != 0:
                                    if first < 0:
                                        first = c
                                    elif _precedes(frame.center[c], frame.center[first]):
                                        first = c
                    expanded_a = sa
                    expanded_b = sb
                cursor = patches.next_contact[cursor]
            patches.next_contact[tail] = seed
        carry_only = int(0)
        if first < 0:
            # No member may carry friction rows this step (gap filters). Keep the
            # region's anchor history on its members with zero weight so a single
            # filtered step does not forget the accumulated positional correction.
            carry_only = int(1)
            first = seed
        second = first
        separation = float(0.0)
        member_start = member_stop
        if pair_flooded != 0:
            member_stop = frame.region_stop[seed]
            second = frame.second[seed]
            separation = frame.separation[seed]
        else:
            nearest = float(1.0e30)
            farthest = float(-1.0e30)
            # Preserve sorted contact order for footprint sums and tie breaking.
            # The collision list follows flood order and must remain unchanged.
            for j in range(index, stop):
                c = frame.indices[j]
                if frame.owner[c] != seed:
                    continue
                frame.members[member_stop] = c
                member_stop += 1
                if carry_only != 0 or frame.eligible[c] != 0:
                    if carry_only == 0:
                        gap = frame.gap[c]
                        nearest = wp.min(nearest, gap)
                        farthest = wp.max(farthest, gap)
                    distance = wp.length_sq(frame.center[c] - frame.center[first])
                    if distance > separation:
                        separation = distance
                        second = c
            # Members separated beyond the touching gate are no friction locations: they would
            # place the region's pooled load where nothing touches.
            gate = wp.max(nearest, 0.0) + _TOUCH_TOLERANCE * frame.radius[seed]
            if farthest > gate:
                relocate = frame.gap[first] > gate
                if relocate:
                    first = -1
                for j in range(member_start, member_stop):
                    c = frame.members[j]
                    if frame.eligible[c] != 0:
                        if frame.gap[c] > gate:
                            frame.eligible[c] = 0
                        elif relocate:
                            if first < 0:
                                first = c
                            elif _precedes(frame.center[c], frame.center[first]):
                                first = c
                second = first
                separation = float(0.0)
                for j in range(member_start, member_stop):
                    c = frame.members[j]
                    if frame.eligible[c] != 0:
                        distance = wp.length_sq(frame.center[c] - frame.center[first])
                        if distance > separation:
                            separation = distance
                            second = c
        anchors = int(1)
        if separation > 1.0e-8 * frame.radius[seed] * frame.radius[seed]:
            anchors = 2
        location0 = frame.center[first]
        location1 = frame.center[second]
        if anchors == 2 and carry_only == 0:
            # Use the footprint's principal extent and its support edges. Picking
            # opposite corners of a narrow rectangle introduces an artificial
            # diagonal friction couple even when the footprint is symmetric.
            origin = location0
            t0, t1 = contact_tangent_basis(frame.normal[seed])
            # Accumulate moments in double precision: contact-order roundoff
            # must not give an isotropic footprint a spurious principal axis.
            # Raw moments also avoid a separate pass to compute the centroid.
            sum_x = wp.float64(0.0)
            sum_y = wp.float64(0.0)
            sum_xx = wp.float64(0.0)
            sum_xy = wp.float64(0.0)
            sum_yy = wp.float64(0.0)
            sum_center = wp.vec3d(0.0)
            members = int(0)
            for j in range(member_start, member_stop):
                c = frame.members[j]
                if frame.eligible[c] != 0:
                    offset = frame.center[c] - origin
                    x = wp.float64(wp.dot(offset, t0))
                    y = wp.float64(wp.dot(offset, t1))
                    sum_x += x
                    sum_y += y
                    sum_xx += x * x
                    sum_xy += x * y
                    sum_yy += y * y
                    point = frame.center[c]
                    sum_center += wp.vec3d(wp.float64(point[0]), wp.float64(point[1]), wp.float64(point[2]))
                    members += 1
            member_count = wp.float64(members)
            xx = float(sum_xx - sum_x * sum_x / member_count)
            xy = float(sum_xy - sum_x * sum_y / member_count)
            yy = float(sum_yy - sum_y * sum_y / member_count)
            spread = wp.sqrt((xx - yy) * (xx - yy) + 4.0 * xy * xy)
            # An isotropic footprint has no distinguished axis; retain its
            # canonical farthest pair instead of amplifying roundoff.
            if spread > 1.0e-6 * (xx + yy):
                largest = 0.5 * (xx + yy + spread)
                axis2 = wp.vec2(xy, largest - xx)
                if xx >= yy:
                    axis2 = wp.vec2(largest - yy, xy)
                axis2 = wp.normalize(axis2)
                axis = axis2[0] * t0 + axis2[1] * t1
                low = float(1.0e30)
                high = float(-1.0e30)
                for j in range(member_start, member_stop):
                    c = frame.members[j]
                    if frame.eligible[c] != 0:
                        projection = wp.dot(frame.center[c] - origin, axis)
                        if projection < low:
                            low = projection
                            first = c
                        if projection > high:
                            high = projection
                            second = c
                # Each anchor takes its axial position from the footprint's
                # extreme, so it spans the full extent, and its transverse offset
                # and height from the mean of the members near that end. A slight
                # shear moves an end mean by O(shear) rather than to a corner. Each
                # end keeps its own height: a rolling body's slip at an anchor
                # grows with the anchor's height error, so level anchors under
                # ends that touch at different heights would steer it.
                mean = sum_center / member_count
                centroid = wp.vec3(float(mean[0]), float(mean[1]), float(mean[2]))
                location0 = centroid + wp.dot(frame.center[first] - centroid, axis) * axis
                location1 = centroid + wp.dot(frame.center[second] - centroid, axis) * axis
                normal = frame.normal[seed]
                across = wp.cross(normal, axis)
                across = wp.normalize(across - axis * wp.dot(across, axis))
                sum0 = wp.vec3d(0.0)
                sum1 = wp.vec3d(0.0)
                count0 = int(0)
                count1 = int(0)
                edge_tolerance = wp.max(1.0e-5 * frame.radius[seed], _SUPPORT_EDGE_FRACTION * (high - low))
                for j in range(member_start, member_stop):
                    c = frame.members[j]
                    if frame.eligible[c] != 0:
                        point = frame.center[c]
                        projection = wp.dot(point - origin, axis)
                        precise_point = wp.vec3d(wp.float64(point[0]), wp.float64(point[1]), wp.float64(point[2]))
                        if projection <= low + edge_tolerance:
                            sum0 += precise_point
                            count0 += 1
                        if projection >= high - edge_tolerance:
                            sum1 += precise_point
                            count1 += 1
                mean0 = sum0 / wp.float64(count0)
                mean1 = sum1 / wp.float64(count1)
                end0 = wp.vec3(float(mean0[0]), float(mean0[1]), float(mean0[2]))
                end1 = wp.vec3(float(mean1[0]), float(mean1[1]), float(mean1[2]))
                location0 = location0 + wp.dot(end0 - centroid, across) * across
                location1 = location1 + wp.dot(end1 - centroid, across) * across
                location0 = location0 + wp.dot(end0 - centroid, normal) * normal
                location1 = location1 + wp.dot(end1 - centroid, normal) * normal
            else:
                # The farthest pair of an odd footprint (three rim contacts of a cylinder) is a chord off the
                # centroid; its anchors would turn a slide into spin and a spin into slide. Keep the pair's
                # direction but put it through the centroid, as for anisotropic footprints. A pair that already
                # straddles the centroid (square corners) stays bitwise unchanged.
                mean = sum_center / member_count
                centroid = wp.vec3(float(mean[0]), float(mean[1]), float(mean[2]))
                normal = frame.normal[seed]
                axis = location1 - location0
                axis -= normal * wp.dot(axis, normal)
                offset = 0.5 * (location0 + location1) - centroid
                offset -= normal * wp.dot(offset, normal)
                tolerance = _CENTERING_TOLERANCE * frame.radius[seed]
                if (
                    wp.length_sq(offset) > tolerance * tolerance
                    and wp.length_sq(axis) > 0.0
                    and not _surface_velocity_varies(contact_surface_velocity, frame, first, second, normal)
                ):
                    axis = wp.normalize(axis)
                    location0 = (
                        centroid
                        + wp.dot(location0 - centroid, axis) * axis
                        + wp.dot(location0 - centroid, normal) * normal
                    )
                    location1 = (
                        centroid
                        + wp.dot(location1 - centroid, axis) * axis
                        + wp.dot(location1 - centroid, normal) * normal
                    )
        # Equal shares put a pure slide's friction resultant at the anchors' midpoint. Place it at the region's
        # center of pressure instead: split the budget by the lever rule along the anchor axis and move the anchor
        # line across onto the center. Both shares lie in [0, 1] and sum to 1, so a pure slide still holds mu N.
        share0 = 1.0 / float(anchors)
        share1 = share0
        body_a = frame.body_a[first]
        body_b = frame.body_b[first]
        # Only a body held by contacts alone (no joint but a free one) on a single static region, with a friction
        # budget. There the projected center of mass estimates the center of pressure (neglecting friction load
        # transfer), and every device computes it alike. Joint loads move it away from there (an articulation link, a
        # rod segment), and so does any eligible contact with another body (a grasp, a stack, a second support that
        # moves); on two static regions it locates only their combined resultant. The solved normal impulses of
        # redundant contacts do not fix it either: their split is the solver's and differs with summation order. All
        # those regions keep equal shares and their anchors.
        if anchors == 2 and carry_only == 0 and (body_a < 0 or body_b < 0):
            pressure_body = body_a
            if pressure_body < 0:
                pressure_body = body_b
            if (
                pressure_body < 0
                or pressure_body >= split_bodies.shape[0]
                or frame.mu[seed][0] + frame.mu[seed][1] <= 0.0
            ):
                pressure_body = -1
            elif split_bodies[pressure_body] == 0 or static_supports[pressure_body] != 1:
                pressure_body = -1
            else:
                # The body's only static pair must hold no eligible contact outside this region.
                for j in range(start, stop):
                    c = frame.indices[j]
                    if frame.owner[c] != seed and frame.eligible[c] != 0:
                        pressure_body = -1
            middle = 0.5 * (location0 + location1)
            normal = frame.normal[seed]
            span = location1 - location0
            span -= normal * wp.dot(span, normal)
            span_sq = wp.length_sq(span)
            if span_sq > 0.0 and pressure_body >= 0 and pressure_body < body_com.shape[0]:
                # The members' extent along and across the span, about the anchors' midpoint.
                across = wp.normalize(wp.cross(normal, span))
                along_low = float(0.0)
                along_high = float(0.0)
                across_low = float(0.0)
                across_high = float(0.0)
                for j in range(member_start, member_stop):
                    member = frame.members[j]
                    if frame.eligible[member] != 0:
                        relative = frame.center[member] - middle
                        along_low = wp.min(along_low, wp.dot(relative, span))
                        along_high = wp.max(along_high, wp.dot(relative, span))
                        across_low = wp.min(across_low, wp.dot(relative, across))
                        across_high = wp.max(across_high, wp.dot(relative, across))
                offset = wp.transform_point(q[pressure_body], body_com[pressure_body]) - middle
                offset -= normal * wp.dot(offset, normal)
                along = wp.dot(offset, span)
                aside = wp.dot(offset, across)
                # A center of mass outside the members' extent along and across the span (a body rocking on an
                # edge) gives no estimate. One within _SHARE_TOLERANCE of the span from the midpoint and from the
                # anchor line keeps equal shares and the anchors in place, so symmetric loads are unchanged bit for bit.
                if along >= along_low and along <= along_high and aside >= across_low and aside <= across_high:
                    along = along / span_sq
                    if wp.abs(along) > _SHARE_TOLERANCE:
                        share1 = wp.clamp(0.5 + along, 0.0, 1.0)
                        share0 = 1.0 - share1
                    if aside * aside > _SHARE_TOLERANCE * _SHARE_TOLERANCE * span_sq and not _surface_velocity_varies(
                        contact_surface_velocity, frame, first, second, normal
                    ):
                        location0 = location0 + aside * across
                        location1 = location1 + aside * across
        for aidx in range(anchors):
            c = first
            if aidx == 1:
                c = second
            location = location0
            if aidx == 1:
                location = location1
            a = frame.body_a[c]
            b = frame.body_b[c]
            n = frame.normal[c]
            r = frame.radius[c]
            surface_a = frame.surface_a[c]
            surface_b = frame.surface_b[c]
            current_gap = wp.dot(_world_point(q, a, surface_a) - _world_point(q, b, surface_b), n)
            chosen = int(-1)
            nearest = float(1.0e30)
            motion = wp.vec3(0.0)
            if prev_start < prev_stop:
                motion = _pose_motion(q, previous_q, a, location) - _pose_motion(q, previous_q, b, location)
            for j in range(prev_start, prev_anchor_stop):
                p = prev.members[j]
                if (
                    prev.valid[p] == 0
                    or prev.used[p] != 0
                    or prev.mu[p][0] != frame.mu[c][0]
                    or prev.mu[p][1] != frame.mu[c][1]
                ):
                    continue
                old_n = prev.normal[p]
                if a >= 0:
                    old_n = wp.transform_vector(q[a], old_n)
                # Reject incompatible normals and positions before transporting
                # the spring or evaluating support witnesses. These are the same
                # gates as below, ordered to avoid work for rejected history.
                if not (wp.dot(old_n, n) >= 0.995):
                    continue
                pa = _world_point(q, a, prev.anchor_a[p])
                pb = _world_point(q, b, prev.anchor_b[p])
                delta = pa - pb
                offset = 0.5 * (pa + pb) - location
                distance = wp.length_sq(offset)
                if not (
                    distance < nearest
                    and distance <= 4.0 * r * r
                    and wp.abs(wp.dot(delta, n)) <= 0.1 * r
                    and wp.abs(wp.dot(offset, n)) <= 0.05 * r
                ):
                    continue
                # Honor the existing contact envelope: a zero-gap test drops
                # valid speculative contacts during a squeeze. Surface
                # witnesses retain penetration during decompression and
                # reject rocking beyond the same envelope as fresh contacts.
                support_gap = wp.dot(_world_point(q, a, prev.surface_a[p]) - _world_point(q, b, prev.surface_b[p]), n)
                if not (support_gap <= wp.max(current_gap, frame.support_gap_limit[c]) + 1.0e-5 * r):
                    continue
                # A separated contact keeps only its own history: witnesses nearer than its gap by
                # more than the touching tolerance belong to a nearer contact, which carries them on.
                if current_gap > _TOUCH_TOLERANCE * r and support_gap < current_gap - _TOUCH_TOLERANCE * r:
                    continue
                error = _carried_displacement(q, prev, p, n)
                error += motion
                tangent_delta = error - n * wp.dot(error, n)
                # The tangential gate bounds uncorrected slip of a carried pair at a
                # tenth of the smaller body's radius, about three times the measured
                # Baumgarte equilibrium separation of a held box at 60 Hz. Tighter
                # gates re-anchor below that equilibrium and turn the correction
                # into creep; genuine sliding is released by ``finish_patch_impulses``.
                if not (wp.length_sq(tangent_delta) <= 0.01 * r * r):
                    continue
                connected = _geometry_adjacent(
                    prev.shape_a[p], prev.shape_b[p], frame.shape_a[c], frame.shape_b[c], shape_transform, shape_radius
                )
                if not connected:
                    for k in range(member_start, member_stop):
                        member = frame.members[k]
                        if _geometry_adjacent(
                            prev.shape_a[p],
                            prev.shape_b[p],
                            frame.shape_a[member],
                            frame.shape_b[member],
                            shape_transform,
                            shape_radius,
                        ):
                            connected = True
                            break
                if connected:
                    chosen = p
                    nearest = distance
            pa = location
            pb = pa
            anchor_a = _local_point(q, a, pa)
            anchor_b = _local_point(q, b, pb)
            carried_impulse = wp.vec3(0.0)
            error = wp.vec3(0.0)
            if chosen >= 0:
                prev.used[chosen] = 1
                error = _carried_displacement(q, prev, chosen, n)
                old_center = 0.5 * (
                    _world_point(q, a, prev.anchor_a[chosen]) + _world_point(q, b, prev.anchor_b[chosen])
                )
                # The two spring samples describe a planar rigid displacement:
                # translation plus twist. Evaluate that field at the new points
                # instead of transferring old lever-arm errors independently.
                # A one-point region carries translation only.
                for j in range(prev_start, prev_anchor_stop):
                    partner = prev.members[j]
                    if partner != chosen and prev.valid[partner] != 0 and prev.owner[partner] == prev.owner[chosen]:
                        other_normal = prev.normal[partner]
                        if a >= 0:
                            other_normal = wp.transform_vector(q[a], other_normal)
                        other_gap = wp.dot(
                            _world_point(q, a, prev.surface_a[partner]) - _world_point(q, b, prev.surface_b[partner]), n
                        )
                        if (
                            wp.dot(other_normal, n) < 0.995
                            or other_gap > wp.max(current_gap, frame.support_gap_limit[c]) + 1.0e-5 * r
                            or (current_gap > _TOUCH_TOLERANCE * r and other_gap < current_gap - _TOUCH_TOLERANCE * r)
                        ):
                            break
                        other_center = 0.5 * (
                            _world_point(q, a, prev.anchor_a[partner]) + _world_point(q, b, prev.anchor_b[partner])
                        )
                        span = other_center - old_center
                        span -= n * wp.dot(span, n)
                        span_sq = wp.length_sq(span)
                        if span_sq > 1.0e-8 * r * r:
                            other_error = _carried_displacement(q, prev, partner, n)
                            spin = wp.dot(other_error - error, wp.cross(n, span)) / span_sq
                            error = 0.5 * (error + other_error) + spin * wp.cross(
                                n, pa - 0.5 * (old_center + other_center)
                            )
                        break
                error += motion
                error -= n * wp.dot(error, n)
                carried_impulse = prev.tangent_impulse[chosen]
            stored_error = error
            if contact_surface_velocity:
                # The rows drive the surface's tangential motion over the coming step, which the next build
                # pairs with that step's pose motion. The velocity is shape 1's relative to shape 0.
                surface_motion = contact_surface_velocity[c] * dt
                if frame.flipped[c] == 0:
                    surface_motion = -surface_motion
                stored_error += surface_motion - n * wp.dot(surface_motion, n)
            if a >= 0:
                stored_error = wp.transform_vector(wp.transform_inverse(q[a]), stored_error)
            frame.displacement[c] = stored_error
            frame.source[c] = chosen
            if carry_only != 0 and chosen < 0:
                # Filtered members only carry existing history; they never start
                # it, because no friction row held the pair during this step.
                continue
            frame.anchor_a[c] = anchor_a
            frame.anchor_b[c] = anchor_b
            frame.surface_a[c] = surface_a
            frame.surface_b[c] = surface_b
            # Default for anchors without friction rows this step; solved rows
            # overwrite it in ``finish_patch_impulses``.
            frame.tangent_impulse[c] = carried_impulse
            frame.valid[c] = 1
            patches.weight[c] = 1.0 / float(anchors)
            patches.share[c] = share0
            if aidx == 1:
                patches.share[c] = share1
            if carry_only != 0:
                patches.weight[c] = 0.0
            if frame.flipped[c] != 0:
                temp = pa
                pa = pb
                pb = temp
                n = -n
            patches.point_a[c] = pa
            patches.point_b[c] = pb
            t0, t1 = contact_tangent_basis(n)
            if frame.flipped[c] != 0:
                error = -error
            patches.phi[c] = wp.vec2(wp.dot(t0, error), wp.dot(t1, error))


@wp.func
def _pair_frozen(frozen_bodies: wp.array[int], frame: _PatchFrame, index: int):
    """Whether either body of the pair of sorted contact ``index`` is frozen; a pair's contacts share their bodies."""
    if frozen_bodies.shape[0] == 0:
        return False
    a = frame.body_a[frame.indices[index]]
    b = frame.body_b[frame.indices[index]]
    return (a >= 0 and frozen_bodies[a] != 0) or (b >= 0 and frozen_bodies[b] != 0)


@wp.func
def _surface_velocity_varies(
    contact_surface_velocity: wp.array[wp.vec3], frame: _PatchFrame, first: int, second: int, normal: wp.vec3
) -> bool:
    """Whether two contacts' sampled surface velocities differ tangentially beyond ``_SURFACE_VELOCITY_TOLERANCE``."""
    if not contact_surface_velocity:
        return False
    # Samples are shape 1's velocity relative to shape 0; orient both in the pair's sorted order.
    v0 = contact_surface_velocity[first]
    if frame.flipped[first] == 0:
        v0 = -v0
    v1 = contact_surface_velocity[second]
    if frame.flipped[second] == 0:
        v1 = -v1
    # Rows drive only the tangential part, so a normal component must not widen the tolerance.
    v0 -= normal * wp.dot(v0, normal)
    v1 -= normal * wp.dot(v1, normal)
    difference = v1 - v0
    scale = wp.max(wp.length_sq(v0), wp.length_sq(v1))
    return wp.length_sq(difference) > _SURFACE_VELOCITY_TOLERANCE * _SURFACE_VELOCITY_TOLERANCE * scale


@wp.func
def _sorted_range(keys: wp.array[wp.int64], n: int, key: wp.int64):
    """Binary search the range of ``key`` in the first ``n`` sorted ``keys``."""
    lo = int(0)
    hi = n
    while lo < hi:
        mid = (lo + hi) // 2
        if keys[mid] < key:
            lo = mid + 1
        else:
            hi = mid
    start = lo
    hi = n
    while lo < hi:
        mid = (lo + hi) // 2
        if keys[mid] <= key:
            lo = mid + 1
        else:
            hi = mid
    return start, lo


@wp.kernel(enable_backward=False)
def _check_frozen_carry(count: wp.array[int], frozen_bodies: wp.array[int], frame: _PatchFrame, prev: _PatchFrame):
    """Flag frozen pairs whose contacts differ from the previous frame's, one thread per sorted contact.

    A frozen pair carries only if its contacts repeat shape for shape in sorted order. Each previous contact's
    sorted position goes to ``prev.used``, so :func:`_carry_frozen_pairs` maps regions across frames directly.
    """
    i = wp.tid()
    n = frame.center.shape[0]
    end = wp.min(count[0], n)
    if i >= end:
        return
    key = frame.keys[i]
    if key == wp.int64(0x7FFFFFFFFFFFFFFF):
        return
    if not _pair_frozen(frozen_bodies, frame, i):
        return
    start, stop = _sorted_range(frame.keys, end, key)
    prev_start, prev_stop = _sorted_range(prev.keys, n, key)
    if prev_stop - prev_start != stop - start:
        frame.carry_failed[start] = 1
        return
    k = i - start
    c = frame.indices[i]
    p = prev.indices[prev_start + k]
    prev.used[p] = k
    if frame.shape_a[c] != prev.shape_a[p] or frame.shape_b[c] != prev.shape_b[p]:
        frame.carry_failed[start] = 1


@wp.kernel(enable_backward=False)
def _carry_frozen_pairs(
    count: wp.array[int],
    q: wp.array[wp.transform],
    frozen_bodies: wp.array[int],
    frame: _PatchFrame,
    prev: _PatchFrame,
):
    """Carry a frozen pair's history unchanged, one thread per sorted contact; its poses repeat and it has no rows."""
    i = wp.tid()
    n = frame.center.shape[0]
    end = wp.min(count[0], n)
    if i >= end:
        return
    key = frame.keys[i]
    if key == wp.int64(0x7FFFFFFFFFFFFFFF):
        return
    if not _pair_frozen(frozen_bodies, frame, i):
        return
    start, stop = _sorted_range(frame.keys, end, key)
    if frame.carry_failed[start] != 0:
        return
    prev_start, _prev_stop = _sorted_range(prev.keys, n, key)
    c = frame.indices[i]
    p = prev.indices[prev_start + i - start]
    frame.source[c] = p
    frame.valid[c] = prev.valid[p]
    frame.displacement[c] = prev.displacement[p]
    frame.tangent_impulse[c] = prev.tangent_impulse[p]
    frame.anchor_a[c] = prev.anchor_a[p]
    frame.anchor_b[c] = prev.anchor_b[p]
    if prev.valid[p] != 0:
        frame.surface_a[c] = prev.surface_a[p]
        frame.surface_b[c] = prev.surface_b[p]
        normal = prev.normal[p]
        a = frame.body_a[frame.indices[start]]
        if a >= 0:
            normal = wp.transform_vector(q[a], normal)
        frame.normal[c] = normal
    owner = prev.owner[p]
    if owner >= 0 and owner < prev.used.shape[0]:
        j = prev.used[owner]
        if j >= 0 and j < stop - start and prev.indices[prev_start + j] == owner:
            frame.owner[c] = frame.indices[start + j]


@wp.kernel(enable_backward=False)
def _store_history(
    q: wp.array[wp.transform],
    frame: _PatchFrame,
    prev: _PatchFrame,
    previous_q: wp.array[wp.transform],
):
    """Carry contact history and input poses, independent of solver velocity passes."""
    c = wp.tid()
    if c < previous_q.shape[0]:
        previous_q[c] = q[c]
    if c >= frame.valid.shape[0]:
        return
    normal = frame.normal[c]
    if frame.valid[c] != 0 and frame.body_a[c] >= 0:
        normal = wp.transform_vector(wp.transform_inverse(q[frame.body_a[c]]), normal)
    prev.keys[c] = frame.keys[c]
    prev.indices[c] = frame.indices[c]
    prev.normal[c] = normal
    prev.displacement[c] = frame.displacement[c]
    prev.mu[c] = frame.mu[c]
    prev.body_a[c] = frame.body_a[c]
    prev.body_b[c] = frame.body_b[c]
    prev.owner[c] = frame.owner[c]
    prev.shape_a[c] = frame.shape_a[c]
    prev.shape_b[c] = frame.shape_b[c]
    prev.anchor_a[c] = frame.anchor_a[c]
    prev.anchor_b[c] = frame.anchor_b[c]
    prev.surface_a[c] = frame.surface_a[c]
    prev.surface_b[c] = frame.surface_b[c]
    prev.valid[c] = frame.valid[c]
    prev.tangent_impulse[c] = frame.tangent_impulse[c]


@wp.kernel(enable_backward=False)
def _reset_history(world_mask: wp.array[wp.bool], world_count: int, body_world: wp.array[int], prev: _PatchFrame):
    """Discard the carried anchors of the selected worlds, or of every world without a mask.

    The mask has the ``(world_count + 1,)`` reset layout; an anchor is discarded when either
    of its bodies belongs to a selected world (the final entry selects global bodies).
    """
    c = wp.tid()
    if prev.valid[c] == 0:
        return
    if world_mask:
        selected = False
        a = prev.body_a[c]
        b = prev.body_b[c]
        if a >= 0 and reset_world_selected(body_world[a], world_mask, world_count):
            selected = True
        if b >= 0 and reset_world_selected(body_world[b], world_mask, world_count):
            selected = True
        if not selected:
            return
    prev.valid[c] = 0


@wp.kernel(enable_backward=False)
def _invalidate_geometry_history(prev: _PatchFrame, bodies: wp.array[int], shapes: wp.array[int]):
    """Discard material points whose supporting geometry changed."""
    c = wp.tid()
    if prev.valid[c] == 0:
        return
    changed = bool(False)
    if prev.shape_a[c] >= 0:
        changed = shapes[prev.shape_a[c]] != 0
    if prev.shape_b[c] >= 0:
        changed = changed or shapes[prev.shape_b[c]] != 0
    if prev.body_a[c] >= 0:
        changed = changed or bodies[prev.body_a[c]] != 0
    if prev.body_b[c] >= 0:
        changed = changed or bodies[prev.body_b[c]] != 0
    if changed:
        prev.valid[c] = 0


@wp.kernel(enable_backward=False)
def _accumulate_body_radius(
    shape_body: wp.array[int],
    shape_collision_radius: wp.array[float],
    shape_transform: wp.array[wp.transform],
    body_radius: wp.array[float],
):
    """Grow each body's radius to cover its shapes' bounding spheres."""
    s = wp.tid()
    body = shape_body[s]
    if body >= 0:
        offset = wp.length(wp.transform_get_translation(shape_transform[s]))
        wp.atomic_max(body_radius, body, shape_collision_radius[s] + offset)


@wp.kernel(enable_backward=False)
def _mark_changed_geometry(
    shape_body: wp.array[int],
    shape_transform: wp.array[wp.transform],
    shape_scale: wp.array[wp.vec3],
    shape_type: wp.array[int],
    shape_source_ptr: wp.array[wp.handle],
    shape_margin: wp.array[float],
    shape_is_solid: wp.array[wp.bool],
    seen_body: wp.array[int],
    seen_transform: wp.array[wp.transform],
    seen_scale: wp.array[wp.vec3],
    seen_type: wp.array[int],
    seen_source_ptr: wp.array[wp.handle],
    seen_margin: wp.array[float],
    seen_is_solid: wp.array[wp.bool],
    changed_shapes: wp.array[int],
    changed_bodies: wp.array[int],
):
    """Flag shapes whose geometry differs from the last snapshot, flag their bodies, and update the snapshot."""
    s = wp.tid()
    body = shape_body[s]
    previous_body = seen_body[s]
    transform = shape_transform[s]
    scale = shape_scale[s]
    changed = (
        body != previous_body
        or shape_type[s] != seen_type[s]
        or shape_source_ptr[s] != seen_source_ptr[s]
        or shape_margin[s] != seen_margin[s]
        or shape_is_solid[s] != seen_is_solid[s]
    )
    for i in range(7):
        changed = changed or transform[i] != seen_transform[s][i]
    for i in range(3):
        changed = changed or scale[i] != seen_scale[s][i]
    changed_shapes[s] = int(changed)
    if not changed:
        return
    # An anchor may have crossed a convex seam since it was created: retire the
    # history of every body that carried or carries this shape.
    if previous_body >= 0:
        changed_bodies[previous_body] = 1
    if body >= 0:
        changed_bodies[body] = 1
    seen_body[s] = body
    seen_transform[s] = transform
    seen_scale[s] = scale
    seen_type[s] = shape_type[s]
    seen_source_ptr[s] = shape_source_ptr[s]
    seen_margin[s] = shape_margin[s]
    seen_is_solid[s] = shape_is_solid[s]


# Shape fields whose change retires friction-anchor history, in _mark_changed_geometry order.
_GEOMETRY_FIELDS = (
    "shape_body",
    "shape_transform",
    "shape_scale",
    "shape_type",
    "shape_source_ptr",
    "shape_margin",
    "shape_is_solid",
)


# Fields of the previous frame that _store_history writes and later steps read.
_CARRIED_HISTORY_FIELDS = frozenset(
    (
        "keys",
        "indices",
        "normal",
        "displacement",
        "mu",
        "body_a",
        "body_b",
        "owner",
        "shape_a",
        "shape_b",
        "anchor_a",
        "anchor_b",
        "surface_a",
        "surface_b",
        "valid",
        "tangent_impulse",
    )
)


@wp.kernel(enable_backward=False)
def _copy_carried_history(
    src: _PatchFrame,
    src_q: wp.array[wp.transform],
    dst: _PatchFrame,
    dst_q: wp.array[wp.transform],
):
    """Copy the carried patch history written by _store_history."""
    c = wp.tid()
    if c < src_q.shape[0]:
        dst_q[c] = src_q[c]
    if c >= src.valid.shape[0]:
        return
    dst.keys[c] = src.keys[c]
    dst.indices[c] = src.indices[c]
    dst.normal[c] = src.normal[c]
    dst.displacement[c] = src.displacement[c]
    dst.mu[c] = src.mu[c]
    dst.body_a[c] = src.body_a[c]
    dst.body_b[c] = src.body_b[c]
    dst.owner[c] = src.owner[c]
    dst.shape_a[c] = src.shape_a[c]
    dst.shape_b[c] = src.shape_b[c]
    dst.anchor_a[c] = src.anchor_a[c]
    dst.anchor_b[c] = src.anchor_b[c]
    dst.surface_a[c] = src.surface_a[c]
    dst.surface_b[c] = src.surface_b[c]
    dst.valid[c] = src.valid[c]
    dst.tangent_impulse[c] = src.tangent_impulse[c]


class _FrictionPatchState:
    """Own preallocated patch frames; never read device counters on the host."""

    def __init__(self, model, capacity, enabled, phi):
        self.view = FrictionPatches()
        self.view.enabled = int(enabled)
        self.view.phi = phi
        self.capacity = capacity
        device = model.device
        n = capacity if enabled else 0
        self.view.weight = wp.zeros(n, dtype=float, device=device)
        self.view.share = wp.zeros(n, dtype=float, device=device)
        self.view.next_contact = wp.full(n, -1, dtype=int, device=device)
        self.view.point_a = wp.zeros(n, dtype=wp.vec3, device=device)
        self.view.point_b = wp.zeros(n, dtype=wp.vec3, device=device)
        self._history_snapshot = None
        if not enabled:
            return
        self.body_world = model.body_world
        self.body_radius = wp.zeros(model.body_count, dtype=float, device=device)
        self._refresh_body_radius(model)
        self._seen_geometry = [wp.clone(getattr(model, name)) for name in _GEOMETRY_FIELDS]
        self._changed_shapes = wp.zeros(model.shape_body.shape[0], dtype=int, device=device)
        self._changed_bodies = wp.zeros(model.body_count, dtype=int, device=device)
        self.current = self._frame(capacity, device)
        self.previous = self._frame(capacity, device)
        # Only the current frame flags failed carries.
        self.previous.carry_failed = wp.zeros(0, dtype=int, device=device)
        self.previous_q = wp.zeros(model.body_count, dtype=wp.transform, device=device)
        # Body pairs large enough for the warp flood: at most one per _FLOOD_MIN_CONTACTS + 1
        # contacts, grown by a fixed grid of warps so the launch does not scale with capacity.
        pair_capacity = capacity // (_FLOOD_MIN_CONTACTS + 1) + 1
        self._flood_pair_list = wp.zeros(pair_capacity, dtype=int, device=device)
        self._flood_pair_count = wp.zeros(1, dtype=int, device=device)
        self._flood_tiles = min(pair_capacity, 1024)
        self._no_frozen_bodies = wp.zeros(0, dtype=int, device=device)
        self._no_body_com = wp.zeros(0, dtype=wp.vec3, device=device)
        self._split_bodies = self._contact_held_bodies(model, device)
        self._static_supports = wp.zeros(self._split_bodies.shape[0], dtype=int, device=device)
        self._no_route_bodies = wp.zeros(0, dtype=wp.int32, device=device)

    @staticmethod
    def _contact_held_bodies(model, device):
        """Flag the bodies held by contacts alone: no joint other than a free joint to the world.

        Only those take the anchor load split; the result is empty for a model without joints.
        """
        body_count = int(getattr(model, "body_count", 0) or 0)
        flags = np.ones(body_count, dtype=np.int32)
        joint_type = getattr(model, "joint_type", None)
        if joint_type is None or body_count == 0:
            return wp.zeros(0, dtype=int, device=device)
        types = joint_type.numpy()
        parents = model.joint_parent.numpy()
        children = model.joint_child.numpy()
        for kind, parent, child in zip(types, parents, children, strict=True):
            if kind == int(JointType.FREE) and parent < 0:
                continue
            for body in (parent, child):
                if 0 <= body < body_count:
                    flags[body] = 0
        return wp.array(flags, dtype=int, device=device)

    def update_geometry(self, model):
        """Refresh body radii and retire history whose geometry changed, on the device."""
        self._refresh_body_radius(model)
        shape_count = model.shape_body.shape[0]
        if shape_count == 0:
            return
        self._changed_bodies.zero_()
        wp.launch(
            _mark_changed_geometry,
            dim=shape_count,
            inputs=[*(getattr(model, name) for name in _GEOMETRY_FIELDS), *self._seen_geometry],
            outputs=[self._changed_shapes, self._changed_bodies],
            device=model.device,
        )
        # Unrelated bodies and static shapes keep their history.
        wp.launch(
            _invalidate_geometry_history,
            dim=self.capacity,
            inputs=[self.previous, self._changed_bodies, self._changed_shapes],
            device=model.device,
        )

    def _refresh_body_radius(self, model):
        self.body_radius.zero_()
        if model.shape_body.shape[0]:
            wp.launch(
                _accumulate_body_radius,
                dim=model.shape_body.shape[0],
                inputs=[model.shape_body, model.shape_collision_radius, model.shape_transform],
                outputs=[self.body_radius],
                device=model.device,
            )

    @staticmethod
    def _frame(n, device):
        frame = _PatchFrame()
        frame.keys = wp.full(2 * n, 0x7FFFFFFFFFFFFFFF, dtype=wp.int64, device=device)
        frame.indices = wp.zeros(2 * n, dtype=int, device=device)
        for field in (
            "center",
            "normal",
            "displacement",
            "anchor_a",
            "anchor_b",
            "surface_a",
            "surface_b",
            "tangent_impulse",
        ):
            setattr(frame, field, wp.zeros(n, dtype=wp.vec3, device=device))
        frame.mu = wp.zeros(n, dtype=wp.vec2, device=device)
        frame.angular = wp.zeros(n, dtype=wp.vec2, device=device)
        frame.radius = wp.zeros(n, dtype=float, device=device)
        frame.support_gap_limit = wp.zeros(n, dtype=float, device=device)
        frame.gap = wp.zeros(n, dtype=float, device=device)
        frame.separation = wp.zeros(n, dtype=float, device=device)
        for field in (
            "body_a",
            "body_b",
            "shape_a",
            "shape_b",
            "flipped",
            "owner",
            "valid",
            "used",
            "source",
            "eligible",
            "members",
            "first",
            "region_stop",
            "second",
            "carry_failed",
        ):
            setattr(frame, field, wp.zeros(n, dtype=int, device=device))
        return frame

    def build(
        self,
        model,
        state,
        contacts,
        *,
        shape_material_mu,
        contact_gap_limit=float("inf"),
        friction_gap_limit=float("inf"),
        frozen_bodies=None,
        angular_mu=None,
        recovery_phi=None,
        dt=0.0,
    ):
        """Build this step's friction patches.

        ``angular_mu`` is ``(torsional, rolling, route)`` with free-rigid angular rows: the per-shape
        coefficients [m] and a per-body flag of the bodies whose contacts take the free-rigid route. Such
        contacts then share a patch only if their pair coefficients match.
        """
        wp.launch(
            _prepare,
            dim=self.capacity,
            inputs=[
                contacts.rigid_contact_count,
                contacts.rigid_contact_shape0,
                contacts.rigid_contact_shape1,
                contacts.rigid_contact_point0,
                contacts.rigid_contact_point1,
                contacts.rigid_contact_normal,
                contacts.rigid_contact_margin0,
                contacts.rigid_contact_margin1,
                model.shape_body,
                shape_material_mu,
                model.shape_material_friction_mode,
                model.shape_gap,
                self.body_radius,
                state.body_q,
                contact_gap_limit,
                friction_gap_limit,
                int(angular_mu is not None),
                angular_mu[0] if angular_mu is not None else model.shape_gap,
                angular_mu[1] if angular_mu is not None else model.shape_gap,
                angular_mu[2] if angular_mu is not None else self._no_route_bodies,
                recovery_phi,
                self.current,
                self.view,
            ],
            device=model.device,
        )
        wp.utils.radix_sort_pairs(self.current.keys, self.current.indices, self.capacity)
        if frozen_bodies is not None:
            wp.launch(
                _check_frozen_carry,
                dim=self.capacity,
                inputs=[contacts.rigid_contact_count, frozen_bodies, self.current, self.previous],
                device=model.device,
            )
            wp.launch(
                _carry_frozen_pairs,
                dim=self.capacity,
                inputs=[contacts.rigid_contact_count, state.body_q, frozen_bodies, self.current, self.previous],
                device=model.device,
            )
        # The warp-per-pair flood matches the serial one exactly; the switch exists so
        # tests can compare them.
        flooded = model.device.is_cuda and getattr(self, "device_flood", True)
        if flooded:
            self._flood_pair_count.zero_()
            wp.launch(
                _list_flood_pairs,
                dim=self.capacity,
                inputs=[
                    self.capacity,
                    contacts.rigid_contact_count,
                    self.current.keys,
                    _FLOOD_MIN_CONTACTS,
                    frozen_bodies if frozen_bodies is not None else self._no_frozen_bodies,
                    self.current,
                    self._flood_pair_list,
                    self._flood_pair_count,
                ],
                device=model.device,
            )
            wp.launch_tiled(
                _flood_regions,
                dim=[self._flood_tiles],
                inputs=[
                    self._flood_tiles,
                    self.capacity,
                    self._flood_pair_list,
                    self._flood_pair_count,
                    contacts.rigid_contact_count,
                    model.shape_transform,
                    model.shape_collision_radius,
                    self.current,
                    self.view,
                ],
                block_dim=32,
                device=model.device,
            )
        # Test fixtures may pass a model without centers of mass: their regions then start with equal shares.
        body_com = getattr(model, "body_com", None)
        if body_com is None:
            body_com = self._no_body_com
        if self._split_bodies.shape[0] > 0:
            self._static_supports.zero_()
            wp.launch(
                _count_static_supports,
                dim=self.capacity,
                inputs=[contacts.rigid_contact_count, self._split_bodies, self.current, self._static_supports],
                device=model.device,
            )
        wp.launch(
            _build,
            dim=self.capacity,
            inputs=[
                contacts.rigid_contact_count,
                state.body_q,
                self.previous_q,
                body_com,
                self._split_bodies,
                self._static_supports,
                model.shape_transform,
                model.shape_collision_radius,
                frozen_bodies if frozen_bodies is not None else self._no_frozen_bodies,
                self.current,
                self.previous,
                self.view,
                int(flooded),
                contacts.rigid_contact_surface_velocity,
                dt,
            ],
            device=model.device,
        )

    def reserve_history_snapshot(self):
        """Allocate the buffers :meth:`snapshot_history` writes; call outside graph capture."""
        if self.view.enabled and self._history_snapshot is None:
            device = self.previous_q.device
            frame = _PatchFrame()
            for name in _PatchFrame.vars:
                count = self.capacity if name in _CARRIED_HISTORY_FIELDS else 0
                setattr(frame, name, wp.empty(count, dtype=getattr(self.previous, name).dtype, device=device))
            self._history_snapshot = (frame, wp.empty_like(self.previous_q))

    def snapshot_history(self):
        """Save the carried history so a repeated solve of the same step can restore it."""
        if not self.view.enabled:
            return
        self.reserve_history_snapshot()
        frame, q = self._history_snapshot
        self._copy_history(self.previous, self.previous_q, frame, q)

    def restore_history(self):
        """Restore the history saved by :meth:`snapshot_history`."""
        if not self.view.enabled or self._history_snapshot is None:
            return
        frame, q = self._history_snapshot
        self._copy_history(frame, q, self.previous, self.previous_q)

    def _copy_history(self, src, src_q, dst, dst_q):
        wp.launch(
            _copy_carried_history,
            dim=max(self.capacity, src_q.shape[0]),
            inputs=[src, src_q],
            outputs=[dst, dst_q],
            device=src_q.device,
        )

    def store(self, state):
        wp.launch(
            _store_history,
            dim=max(self.capacity, self.previous_q.shape[0]),
            inputs=[state.body_q, self.current, self.previous, self.previous_q],
            device=state.body_q.device,
        )

    def reset(self, world_mask, world_count):
        """Discard the carried anchors of the worlds selected by a ``(world_count + 1,)`` mask."""
        wp.launch(
            _reset_history,
            dim=self.capacity,
            inputs=[world_mask, world_count, self.body_world, self.previous],
            device=self.body_world.device,
        )


@wp.func
def patch_normal_load(parents: wp.array2d[int], impulses: wp.array2d[float], world: int, first: int):
    """Sum a region's live normal impulses; -1 terminates ordinary point contacts.

    A contact row's parent field links the next normal in its region (a circular
    list). Friction rows still point to their adjacent normal row. Other row
    families retain their original parent semantics.
    """
    load = impulses[world, first]
    row = parents[world, first]
    while row >= 0 and row != first:
        load += impulses[world, row]
        row = parents[world, row]
    return load


@wp.kernel(enable_backward=False)
def link_patch_rows(
    count: wp.array[int],
    patches: FrictionPatches,
    world: wp.array[int],
    slot: wp.array[int],
    path: wp.array[int],
    slots_needed: wp.array[int],
    route: int,
    parents: wp.array2d[int],
    mu: wp.array2d[float],
):
    """Link only allocated rows and divide the Coulomb budget among surviving anchors.

    Row builders write the unscaled friction coefficient; this kernel scales it by each
    anchor's share (the lever rule at the center of pressure for two anchors with
    rows, else one over their count), so the pooled normal load is shared exactly once. Angular rows sit on one anchor per patch and keep the whole coefficient.
    """
    c = wp.tid()
    if c >= count[0] or slot[c] < 0 or path[c] != route:
        return
    row = patches.next_contact[c]
    if row < 0:
        return
    next_slot = slot[c]
    anchors = int(patches.weight[c] > 0.0 and slots_needed[c] >= 3)
    while row != c:
        if slot[row] >= 0 and path[row] == route and world[row] == world[c]:
            if next_slot == slot[c]:
                next_slot = slot[row]
            if patches.weight[row] > 0.0 and slots_needed[row] >= 3:
                anchors += 1
            if patches.weight[c] == 0.0:
                break
        row = patches.next_contact[row]
    parents[world[c], slot[c]] = next_slot
    if patches.weight[c] > 0.0 and slots_needed[c] >= 3 and anchors > 0:
        share = 1.0 / float(anchors)
        if anchors == 2:
            share = patches.share[c]
        for t in range(1, 3):
            mu[world[c], slot[c] + t] *= share


@wp.func
def warmstart_dt_scale(dt: float, history: wp.array[float]):
    """Ratio of the step to the previous solver step stored in ``history[0]``; 1 without history."""
    previous = history[0]
    if previous > 0.0:
        return dt / previous
    return 1.0


@wp.kernel(enable_backward=False)
def seed_patch_impulses(
    count: wp.array[int],
    frame: _PatchFrame,
    prev: _PatchFrame,
    q: wp.array[wp.transform],
    world: wp.array[int],
    slot: wp.array[int],
    path: wp.array[int],
    slots_needed: wp.array[int],
    route: int,
    parents: wp.array2d[int],
    mu: wp.array2d[float],
    impulses: wp.array2d[float],
    decay: float,
    dt: float,
    history: wp.array[float],
):
    """Transport cached patch impulses and project every anchor's seed onto its patch cone.

    Anchors without patch history keep the contact-matched warm start, bounded by the region's load.
    Carried impulses are scaled by ``decay`` and by the step ratio :func:`warmstart_dt_scale`.
    """
    c = wp.tid()
    if c >= count[0] or path[c] != route or slot[c] < 0 or slots_needed[c] < 3:
        return
    w = world[c]
    s = slot[c]
    value = wp.vec2(impulses[w, s + 1], impulses[w, s + 2])
    source = frame.source[c]
    if source >= 0:
        tangent = prev.tangent_impulse[source] * (decay * warmstart_dt_scale(dt, history))
        if frame.body_a[c] >= 0:
            tangent = wp.transform_vector(q[frame.body_a[c]], tangent)
        n = frame.normal[c]
        if frame.flipped[c] != 0:
            n = -n
            tangent = -tangent
        t0, t1 = contact_tangent_basis(n)
        value = wp.vec2(wp.dot(tangent, t0), wp.dot(tangent, t1))
    radius = wp.max(mu[w, s + 1] * patch_normal_load(parents, impulses, w, s), 0.0)
    magnitude = wp.length(value)
    if magnitude > radius and magnitude > 0.0:
        value *= radius / magnitude
    impulses[w, s + 1] = value[0]
    impulses[w, s + 2] = value[1]


@wp.func
def _point_velocity(
    q: wp.array[wp.transform],
    qd: wp.array[wp.spatial_vector],
    com: wp.array[wp.vec3],
    body_to_articulation: wp.array[int],
    body: int,
    anchor: wp.vec3,
):
    # Contact rows see a body outside every articulation at zero velocity, so its published velocity is ignored.
    velocity = wp.vec3(0.0)
    if body >= 0 and body_to_articulation[body] >= 0:
        velocity = velocity_at_point(qd[body], wp.transform_vector(q[body], anchor - com[body]))
    return velocity


_SLIP_SATURATION_TOLERANCE = wp.constant(0.05)
"""Fraction of the Coulomb radius by which a slipping anchor's friction may fall short and still count as saturated.

Gauss-Seidel clamps each anchor against the pooled normal load it sees mid-sweep. On a footprint with redundant
contacts the later normal rows keep moving that load, so a sliding anchor can end a few percent inside the final cone.
"""


@wp.kernel(enable_backward=False)
def finish_patch_impulses(
    count: wp.array[int],
    frame: _PatchFrame,
    q: wp.array[wp.transform],
    q_out: wp.array[wp.transform],
    qd_out: wp.array[wp.spatial_vector],
    com: wp.array[wp.vec3],
    body_to_articulation: wp.array[int],
    contact_surface_velocity: wp.array[wp.vec3],
    world: wp.array[int],
    slot: wp.array[int],
    path: wp.array[int],
    slots_needed: wp.array[int],
    route: int,
    parents: wp.array2d[int],
    mu: wp.array2d[float],
    impulses: wp.array2d[float],
    dt: float,
):
    """Cache solved friction and release saturated anchors with tangential motion.

    The motion tolerance is relative to geometry and timestep. Merely resting at the
    Coulomb limit does not prove sliding, so it must not erase static history.
    """
    c = wp.tid()
    if c >= count[0] or frame.valid[c] == 0:
        return
    if slot[c] < 0:
        # Capacity rejection provides no solved normal load; preserve the
        # geometrically supported history until rows are available again.
        return
    if path[c] != route:
        return
    w = world[c]
    s = slot[c]
    load = patch_normal_load(parents, impulses, w, s)
    if load <= 0.0:
        # A speculative region cannot accumulate a spring while unsupported
        # and apply that error when it later lands (common on curved meshes).
        frame.valid[c] = 0
        return
    if slots_needed[c] < 3:
        # Friction was filtered, but its normal rows still prove support.
        return
    n = frame.normal[c]
    t0, t1 = contact_tangent_basis(n)
    if frame.flipped[c] != 0:
        t0, t1 = contact_tangent_basis(-n)
    tangent = impulses[w, s + 1] * t0 + impulses[w, s + 2] * t1
    if frame.flipped[c] != 0:
        tangent = -tangent
    stored = tangent
    a = frame.body_a[c]
    b = frame.body_b[c]
    if a >= 0:
        stored = wp.transform_vector(wp.transform_inverse(q[a]), tangent)
    frame.tangent_impulse[c] = stored
    radius = wp.max(mu[w, s + 1] * load, 0.0)
    speed = _point_velocity(q_out, qd_out, com, body_to_articulation, a, frame.anchor_a[c]) - _point_velocity(
        q_out, qd_out, com, body_to_articulation, b, frame.anchor_b[c]
    )
    if contact_surface_velocity:
        if frame.flipped[c] == 0:
            speed -= contact_surface_velocity[c]
        else:
            speed += contact_surface_velocity[c]
    # Check opposing tangential motion to distinguish slipping from impending slip.
    if radius > 0.0 and wp.length(tangent) >= (1.0 - _SLIP_SATURATION_TOLERANCE) * radius:
        if wp.dot(speed, tangent) < -radius * (1.0e-5 * frame.radius[c] / dt):
            frame.valid[c] = 0
