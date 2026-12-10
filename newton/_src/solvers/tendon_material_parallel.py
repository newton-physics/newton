# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Cooperative stick/slip projection for taut tendon components on CUDA."""

import numpy as np
import warp as wp


def _direct_parallel_ids(ids, segments, sm_count):
    """Reserve cooperative warps for chains without enough peers to saturate scalar CUDA."""
    lengths = segments[ids]
    # Count equal or longer chains together: many short tendons needn't displace a few long ones.
    peers = len(ids) - np.searchsorted(np.sort(lengths), lengths)
    # Loaded reversal crossover on A40: ~1k, 2k, and 2.5-3k tendons at 7, 16, and 32+ segments.
    budget = sm_count * np.minimum(32, (3 * lengths + 1) // 2)
    return ids[peers <= budget]


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
constexpr int capacity = 256;
constexpr unsigned mask = 0xffffffffu;
const int lane = threadIdx.x, a = starts.data[t], base = a - t, n = ends.data[t] - a - 1;
if (lane == 0)
    ok.data[t] = 0;
if (n < 5 || n > capacity || compliance.data[t] <= 0.f)
    return;
__shared__ double geom[capacity], trial_material[capacity], initial_strain[capacity], cap[capacity],
    force_at_cell[capacity], cell_material[capacity], tangent[capacity], forward_slip[capacity],
    reverse_slip[capacity], forward_step[capacity], reverse_step[capacity], residual_scale[capacity],
    damping_min[capacity], damping_max[capacity];
__shared__ double lower[capacity], diagonal[capacity], upper[capacity], rhs[capacity];
double ea = 1. / double(compliance.data[t]), viscous_stiffness = double(damping.data[t]) / dt;
auto sum = [](double x) {
    for (int k = 16; k; k /= 2)
        x += __shfl_down_sync(0xffffffffu, x, k);
    return __shfl_sync(0xffffffffu, x, 0);
};
bool eligible = true;
double total_stretch = 0.;
bool nonpositive_stretch = false;
for (int j = lane; j < n; j += 32) {
    const int i = base + j;
    eligible &= active.data[i] != 0 && length.data[i] > 0.f;
    if (j < n - 1)
        eligible &= left.data[a + j + 1] == i && right.data[a + j + 1] == i + 1;
    geom[j] = length.data[i];
    trial_material[j] = geom[j] - double(stretch.data[i]);
    total_stretch += double(stretch.data[i]);
    nonpositive_stretch |= stretch.data[i] <= 0.f;
    initial_strain[j] = initial.data[i];
    cap[j] = (j + 1 < n) ? double(ratio.data[a + j + 1]) : 1.;
    const float visc0 = force.data[i], b = coefficient.data[i];
    damping_min[j] = double(fminf(visc0, 0.f) + b * others.data[i][0]);
    damping_max[j] = double(fmaxf(visc0, 0.f) + b * others.data[i][1]);
    eligible &= trial_material[j] > 1.e-6 && cap[j] >= 1.;
    forward_slip[j] = reverse_slip[j] = forward_step[j] = reverse_step[j] = 0.;
}
if (!__all_sync(mask, eligible))
    return;
// Transfer conserves material. A nonpositive sum cannot give a strictly taut chain.
if (__any_sync(mask, nonpositive_stretch) && sum(total_stretch) <= 0.)
    return;
if (lane == 0)
    ok.data[t] = -1;
__syncwarp();
auto material = [&](int j, double m, double &slope) {
    const double x = geom[j] - m;
    const double inv = 1. / fmax(m, 1e-6), strain = x * inv;
    const double segment_floor = roots.data[base + j] == base + j ? floor_c : 0.;
    const double c = fmax(fmax(segment_floor, 1.e-6 / ea), m / ea);
    const double visc = viscous_stiffness * (strain - initial_strain[j]);
    const double elastic_slope = m > fmax(segment_floor * ea, 1.e-6) ? ea * geom[j] * inv * inv : 1. / c;
    slope =
        elastic_slope +
        ((visc > damping_min[j] && visc < damping_max[j]) ? viscous_stiffness * geom[j] * inv * inv : 0.);
    // Extend the tensile branch only for Newton trial iterates. A published
    // candidate must be strictly taut and pass the actual unilateral law.
    return x / c + fmax(damping_min[j], fmin(damping_max[j], visc));
};
for (int j = lane; j < n; j += 32) {
    material(j, trial_material[j], tangent[j]);
}
__syncwarp();
for (int j = lane; j < n - 1; j += 32) {
    residual_scale[j] = 1. / fmax(1e-12, tangent[j] + tangent[j + 1]);
}
__syncwarp();
double smoothing = 1.e-14;
// A zero residual pairs a nonnegative slip with its one-sided capstan gap.
auto fischer_burmeister = [&](double a, double b, double &A, double &B) {
    double r = sqrt(a * a + b * b + 2. * smoothing * smoothing);
    if (r == 0.) {
        A = B = 1. - 0.7071067811865475;
        return 0.;
    }
    A = (a > 0) ? (b * b + 2. * smoothing * smoothing) / (r * (r + a)) : 1. - a / r;
    B = (b > 0) ? (a * a + 2. * smoothing * smoothing) / (r * (r + b)) : 1. - b / r;
    return a + b > 0 ? (2. * (a * b - smoothing * smoothing)) / (a + b + r) : a + b - r;
};
auto merit = [&](double alpha) {
    double v = 0.;
    for (int j = lane; j < n; j += 32) {
        double x = (j < n - 1
                        ? forward_slip[j] - reverse_slip[j] + alpha * (forward_step[j] - reverse_step[j])
                        : 0.),
               y = (j ? forward_slip[j - 1] - reverse_slip[j - 1] +
                            alpha * (forward_step[j - 1] - reverse_step[j - 1])
                      : 0.);
        double m = trial_material[j] + x - y;
        cell_material[j] = m;
        if (m <= 0.)
            v += 1e8;
        force_at_cell[j] = material(j, fmax(1e-16, m), tangent[j]);
    }
    __syncwarp();
    for (int j = lane; j < n - 1; j += 32) {
        double A, B,
            fp = fischer_burmeister(forward_slip[j] + alpha * forward_step[j],
                                    residual_scale[j] * (cap[j] * force_at_cell[j + 1] - force_at_cell[j]),
                                    A, B),
            fm = fischer_burmeister(reverse_slip[j] + alpha * reverse_step[j],
                                    residual_scale[j] * (cap[j] * force_at_cell[j] - force_at_cell[j + 1]),
                                    A, B);
        v += fp * fp + fm * fm;
    }
    return sum(v);
};
double material_norm_sq = 0.;
for (int j = lane; j < n; j += 32)
    material_norm_sq += trial_material[j] * trial_material[j];
material_norm_sq = sum(material_norm_sq);
double length_tol = 1.e-15 + 16. * 2.220446049250313e-16 * sqrt(material_norm_sq);
double length_tol_sq = length_tol * length_tol;
double residual_sq = merit(0.);
int iteration = 0;
auto material_at_tension = [&](int j, double tension, double &deriv) {
    double inv = 1. / (ea + viscous_stiffness),
           e = (tension + viscous_stiffness * initial_strain[j]) * inv;
    const double visc = tension - ea * e;
    if (visc < damping_min[j] || visc > damping_max[j]) {
        inv = 1. / ea;
        e = (tension - fmax(damping_min[j], fmin(damping_max[j], visc))) * inv;
    }
    const double m = geom[j] / (1. + fmax(0., e));
    deriv = -m * inv / (1. + fmax(0., e));
    return m;
};
// Hold the slip directions fixed for a trial. On each sliding interval all
// tensions are multiples of one end tension, fixed by its total material.
if (n <= 32 && residual_sq > length_tol_sq) {
    const int j = lane < n ? lane : n - 1;
    const bool edge = lane < n - 1;
    const double initial_force = force_at_cell[j];
    const double next_force = __shfl_down_sync(mask, initial_force, 1);
    int sign = 0;
    if (edge) {
        const double previous = warm.data[t] ? flow.data[base + lane] : 0.;
        sign = previous > 0. ? 1 : (previous < 0. ? -1 : 0);
        if (!sign)
            sign = initial_force > cap[j] * next_force ? 1 : (next_force > cap[j] * initial_force ? -1 : 0);
    }
    bool accepted = false;
    for (int pass = 0; pass < 6; ++pass) {
        const unsigned stops = __ballot_sync(mask, !sign);
        unsigned earlier = stops & ((1u << lane) - 1u);
        int lo = earlier ? 32 - __clz(earlier) : 0;
        int hi = __ffs(stops & (~0u << lane)) - 1;
        double weight = sign > 0 ? 1. / cap[j] : (sign < 0 ? cap[j] : 1.);
        weight = __shfl_up_sync(mask, weight, 1);
        if (lane == lo) weight = 1.;
        for (int h = 1; h < n; h *= 2) {
            double other = __shfl_up_sync(mask, weight, h);
            if (lane >= lo + h) weight *= other;
        }
        if (!__all_sync(mask, lane >= n || (weight > 1.e-12 && weight < 1.e12))) break;
        auto interval_sum = [&](double x) {
            for (int h = 1; h < n; h *= 2) {
                double other = __shfl_up_sync(mask, x, h);
                if (lane >= lo + h) x += other;
            }
            return x;
        };
        double q = fmax(0., __shfl_sync(mask, initial_force, lo));
        double m = trial_material[j];
        for (int it = 0; it < 9; ++it) {
            double deriv;
            m = material_at_tension(j, q * weight, deriv);
            double v = interval_sum(m - trial_material[j]);
            double tangent_sum = interval_sum(-deriv * weight);
            v = __shfl_sync(mask, v, hi);
            tangent_sum = __shfl_sync(mask, tangent_sum, hi);
            if (__all_sync(mask, lane >= n || fabs(v) <= length_tol * .125)) break;
            if (fabs(v) > length_tol * .125) q = fmax(0., q + v / tangent_sum);
        }
        double net = interval_sum(m - trial_material[j]);
        if (!sign) net = 0.;
        double before = __shfl_up_sync(mask, net, 1);
        m = trial_material[j] + (lane < n ? net : 0.) - (lane ? before : 0.);
        double deriv, f = material(j, fmax(1.e-16, m), deriv);
        double fr = __shfl_down_sync(mask, f, 1);
        if (!__all_sync(mask, lane >= n || (m > 1.e-6 && f > 0. && isfinite(f)))) break;
        int next_sign = sign;
        if (edge) {
            const double ft = 2.e-8 + 1.e-10 * fmax(f, fr);
            if (sign && net * sign < -8. * length_tol) next_sign = 0;
            else if (!sign) next_sign = f > cap[j] * fr + ft ? 1 : (fr > cap[j] * f + ft ? -1 : 0);
        }
        if (__all_sync(mask, sign == next_sign)) {
            if (edge) {
                forward_slip[j] = fmax(net, 0.);
                reverse_slip[j] = fmax(-net, 0.);
            }
            __syncwarp();
            residual_sq = merit(0.);
            accepted = residual_sq <= length_tol_sq;
            break;
        }
        sign = next_sign;
    }
    if (!accepted) {
        if (edge) forward_slip[j] = reverse_slip[j] = 0.;
        __syncwarp();
        residual_sq = merit(0.);
    }
}
if (warm.data[t] && residual_sq > length_tol_sq) {
    for (int j = lane; j < n - 1; j += 32) {
        double guess = flow.data[base + j];
        forward_slip[j] = fmax(guess, 0.);
        reverse_slip[j] = fmax(-guess, 0.);
    }
    __syncwarp();
    double trial = merit(0.);
    if (trial < residual_sq)
        residual_sq = trial;
    else {
        for (int j = lane; j < n - 1; j += 32) {
            forward_slip[j] = 0.;
            reverse_slip[j] = 0.;
        }
        __syncwarp();
        residual_sq = merit(0.);
    }
}
// A long wrapped interval can absorb most of an end displacement before its
// middle slips. Predict that local equilibrium, then solve and verify globally.
bool use_seed = false;
for (int j = lane; j < n; j += 32) {
    const int root = roots.data[base + j] - base;
    if (j != root && geom[j] > geom[root])
        use_seed = true;
}
if (__any_sync(mask, use_seed) && residual_sq > length_tol_sq) {
    for (int j = lane; j < n; j += 32) {
        rhs[j] = forward_slip[j];
        diagonal[j] = reverse_slip[j];
        double k;
        lower[j] = material(j, trial_material[j], k);
    }
    __syncwarp();
    if (lane == 0) {
        int first = 0;
        while (first < n) {
            int root = roots.data[base + first] - base, end = first + 1;
            while (end < n && roots.data[base + end] - base == root)
                ++end;
            upper[root] = 1.;
            for (int j = root - 1; j >= first; --j)
                upper[j] = fmin(1.e30, upper[j + 1] * cap[j]);
            for (int j = root + 1; j < end; ++j)
                upper[j] = fmin(1.e30, upper[j - 1] * cap[j - 1]);
            first = end;
        }
    }
    __syncwarp();
    int first = 0;
    while (first < n) {
        int root = roots.data[base + first] - base, end = first + 1;
        while (end < n && roots.data[base + end] - base == root)
            ++end;
        double p = fmax(1.e-9, lower[root]), low = 0., high = HUGE_VAL;
        for (int it = 0; it < 40; ++it) {
            double v = 0., slope = 0.;
            for (int j = first + lane; j < end; j += 32) {
                const double a = p / upper[j], b = p * upper[j], q = fmax(a, fmin(b, lower[j]));
                double deriv;
                v += material_at_tension(j, q, deriv) - trial_material[j];
                if (j == root || q == a || q == b)
                    slope += deriv * (q / p);
            }
            v = sum(v);
            slope = sum(slope);
            if (fabs(v) <= length_tol)
                break;
            if (v > 0.)
                low = p;
            else
                high = p;
            double next = p - v / slope;
            if (!isfinite(next) || next <= low || next >= high)
                next = isfinite(high) ? .5 * (low + high) : 2. * p;
            p = next;
        }
        for (int j = first + lane; j < end; j += 32) {
            double deriv;
            force_at_cell[j] =
                material_at_tension(j, fmax(p / upper[j], fmin(p * upper[j], lower[j])), deriv) - trial_material[j];
        }
        first = end;
    }
    __syncwarp();
    for (int stride = 1; stride < n; stride *= 2) {
        double tmp[8];
        for (int j = lane, k = 0; j < n; j += 32, ++k)
            tmp[k] = force_at_cell[j] + (j >= stride ? force_at_cell[j - stride] : 0.);
        __syncwarp();
        for (int j = lane, k = 0; j < n; j += 32, ++k)
            force_at_cell[j] = tmp[k];
        __syncwarp();
    }
    for (int j = lane; j < n - 1; j += 32) {
        forward_slip[j] = fmax(0., force_at_cell[j]);
        reverse_slip[j] = fmax(0., -force_at_cell[j]);
    }
    __syncwarp();
    const double score = merit(0.);
    if (score < residual_sq)
        residual_sq = score;
    else {
        for (int j = lane; j < n - 1; j += 32) {
            forward_slip[j] = rhs[j];
            reverse_slip[j] = diagonal[j];
        }
        __syncwarp();
        residual_sq = merit(0.);
    }
}
if (residual_sq > fmax(1e-24, length_tol_sq)) {
    smoothing = fmax(1.e-14, fmin(.05 * sqrt(material_norm_sq / n), .3 * sqrt(residual_sq / n)));
    residual_sq = merit(0.);
}
for (; iteration < 240; iteration++) {
    if (smoothing > 1.00001e-14 && residual_sq < .05 * n * smoothing * smoothing) {
        smoothing = fmax(1e-14, smoothing * .065);
        residual_sq = merit(0.);
    }
    if (residual_sq <= length_tol_sq && smoothing <= 1.00001e-14)
        break;
    for (int j = lane; j < n - 1; j += 32) {
        double ap, bp, am, bm,
            fp = fischer_burmeister(forward_slip[j],
                                    residual_scale[j] * (cap[j] * force_at_cell[j + 1] - force_at_cell[j]),
                                    ap, bp),
            fm = fischer_burmeister(reverse_slip[j],
                                    residual_scale[j] * (cap[j] * force_at_cell[j] - force_at_cell[j + 1]),
                                    am, bm);
        double al = residual_scale[j] * (bp * am + cap[j] * bm * ap),
               be = residual_scale[j] * (cap[j] * bp * am + bm * ap);
        lower[j] = -al * tangent[j];
        upper[j] = -be * tangent[j + 1];
        diagonal[j] = ap * am - lower[j] - upper[j];
        rhs[j] = -fp * am + fm * ap;
        if (j == 0)
            lower[j] = 0.;
        if (j == n - 2)
            upper[j] = 0.;
    }
    __syncwarp();
    // Parallel cyclic reduction of the tridiagonal system for net material transfer.
    for (int stride = 1; stride < n - 1; stride *= 2) {
        double aa[8], bb[8], cc[8], rr[8];
        for (int j = lane, k = 0; j < n - 1; j += 32, k++) {
            int l = j - stride, h = j + stride;
            double left = l >= 0 ? -lower[j] / diagonal[l] : 0.,
                   right = h < n - 1 ? -upper[j] / diagonal[h] : 0.;
            aa[k] = l >= 0 ? left * lower[l] : 0.;
            cc[k] = h < n - 1 ? right * upper[h] : 0.;
            bb[k] = diagonal[j] + (l >= 0 ? left * upper[l] : 0.) + (h < n - 1 ? right * lower[h] : 0.);
            rr[k] = rhs[j] + (l >= 0 ? left * rhs[l] : 0.) + (h < n - 1 ? right * rhs[h] : 0.);
        }
        __syncwarp();
        for (int j = lane, k = 0; j < n - 1; j += 32, k++) {
            lower[j] = aa[k];
            diagonal[j] = bb[k];
            upper[j] = cc[k];
            rhs[j] = rr[k];
        }
        __syncwarp();
    }
    for (int j = lane; j < n - 1; j += 32) {
        rhs[j] /= diagonal[j];
    }
    __syncwarp();
    for (int j = lane; j < n - 1; j += 32) {
        double x = rhs[j], dtl = -tangent[j] * (x - (j ? rhs[j - 1] : 0.)),
               dtr = -tangent[j + 1] * ((j == n - 2 ? 0. : rhs[j + 1]) - x);
        double ap, bp, am, bm,
            fp = fischer_burmeister(forward_slip[j],
                                    residual_scale[j] * (cap[j] * force_at_cell[j + 1] - force_at_cell[j]),
                                    ap, bp),
            fm = fischer_burmeister(reverse_slip[j],
                                    residual_scale[j] * (cap[j] * force_at_cell[j] - force_at_cell[j + 1]),
                                    am, bm);
        if (ap > am) {
            forward_step[j] = (-fp - bp * residual_scale[j] * (cap[j] * dtr - dtl)) / ap;
            reverse_step[j] = forward_step[j] - x;
        } else {
            reverse_step[j] = (-fm - bm * residual_scale[j] * (cap[j] * dtl - dtr)) / am;
            forward_step[j] = reverse_step[j] + x;
        }
    }
    __syncwarp();
    double a = 1., v = merit(a);
    int ls = 0;
    while (ls < 22 && !(v <= residual_sq * (1. - 1.e-4 * a))) {
        a *= .5;
        v = merit(a);
        ls++;
    }
    if (!isfinite(v) || v >= residual_sq) {
        merit(0.);
        break;
    }
    for (int j = lane; j < n - 1; j += 32) {
        forward_slip[j] += a * forward_step[j];
        reverse_slip[j] += a * reverse_step[j];
    }
    __syncwarp();
    residual_sq = v;
}

bool valid = isfinite(residual_sq) && residual_sq <= length_tol_sq;
for (int j = lane; j < n; j += 32) {
    valid &= isfinite(cell_material[j]) && cell_material[j] >= 1.e-6 && geom[j] > cell_material[j] &&
             force_at_cell[j] > 0.;
    if (j < n - 1) {
        double f = forward_slip[j] - reverse_slip[j], b = cap[j] * force_at_cell[j + 1] - force_at_cell[j],
               d = cap[j] * force_at_cell[j] - force_at_cell[j + 1];
        double ft = 2e-8 + 1e-10 * fmax(force_at_cell[j], force_at_cell[j + 1]);
        valid &= b >= -ft && d >= -ft && (fabs(f) <= 8. * length_tol || fabs(f > 0. ? b : d) <= ft);
    }
}
if (!__all_sync(mask, valid)) {
    if (lane == 0 && residual_sq <= length_tol_sq)
        ok.data[t] = -2;
    return;
}
for (int j = lane; j < n; j += 32) {
    double f = j + 1 < n ? forward_slip[j] - reverse_slip[j] : 0.;
    // At a sticking interface the regularized equations give a tiny nonzero
    // displacement. Publish exact stick when both friction inequalities are strict.
    if (j + 1 < n && fabs(f) <= 8. * length_tol && cap[j] * force_at_cell[j + 1] > force_at_cell[j] &&
        cap[j] * force_at_cell[j] > force_at_cell[j + 1])
        f = 0.;
    flow.data[base + j] = f;
}
if (lane == 0) {
    ok.data[t] = 1;
    warm.data[t] = 1;
}
#endif
""")
def _project(
    t: int,
    dt: float,
    floor_c: float,
    starts: wp.array[int],
    ends: wp.array[int],
    roots: wp.array[int],
    active: wp.array[int],
    left: wp.array[int],
    right: wp.array[int],
    length: wp.array[float],
    stretch: wp.array[float],
    initial: wp.array[float],
    ratio: wp.array[float],
    compliance: wp.array[float],
    damping: wp.array[float],
    force: wp.array[float],
    coefficient: wp.array[float],
    others: wp.array[wp.vec2],
    flow: wp.array[wp.float64],
    warm: wp.array[int],
    ok: wp.array[int],
): ...


@wp.kernel(enable_backward=False)
def project_parallel(
    dt: float,
    floor_c: float,
    tendon_ids: wp.array[int],
    starts: wp.array[int],
    ends: wp.array[int],
    roots: wp.array[int],
    active: wp.array[int],
    left: wp.array[int],
    right: wp.array[int],
    length: wp.array[float],
    stretch: wp.array[float],
    initial: wp.array[float],
    ratio: wp.array[float],
    compliance: wp.array[float],
    damping: wp.array[float],
    force: wp.array[float],
    coefficient: wp.array[float],
    others: wp.array[wp.vec2],
    flow: wp.array[wp.float64],
    warm: wp.array[int],
    ok: wp.array[int],
):
    row = wp.tid() // 32
    t = tendon_ids[row] if tendon_ids else row
    _project(
        t,
        dt,
        floor_c,
        starts,
        ends,
        roots,
        active,
        left,
        right,
        length,
        stretch,
        initial,
        ratio,
        compliance,
        damping,
        force,
        coefficient,
        others,
        flow,
        warm,
        ok,
    )
