# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Array, launch and Jacobian helpers for the backward pass."""

from typing import Any

import warp as wp
from mujoco_warp._src import math, util_pkg

wp.set_module_options({"enable_backward": False})


# TODO(team): Pass cuda_max_registers directly once the minimum Warp supports it.
def register_limit(limit: int | None) -> dict:
    """Return the optional per-kernel CUDA register limit on supported Warp versions."""
    if limit is not None and util_pkg.check_version("warp-lang>=1.18", installed=wp.__version__):
        return {"cuda_max_registers": limit}
    return {}


def body_tile_size(nbody: int, max_size: int) -> int:
    """Returns the power-of-two tile for body reductions, from 32 to max_size."""
    return min(max_size, max(32, 1 << (nbody - 1).bit_length()))


@wp.func
def jac_dof_pos(
    # In:
    jacp: wp.vec3,
    jacr: wp.vec3,
    point: wp.vec3,
    anchor: wp.vec3,
    rotation: wp.quat,
    local_point: wp.vec3,
    free_body: bool,
) -> wp.vec3:
    """Evaluates a point's positional Jacobian without cancelling COM-relative offsets."""
    if jacr == wp.vec3():
        return jacp
    offset = point - anchor
    if free_body:
        offset = math.rot_vec_quat(local_point, rotation)
    return wp.cross(jacr, offset)


@wp.kernel
def sub_cols(a: wp.array2d[float], b: wp.array2d[float], out: wp.array2d[float]):
    w, i = wp.tid()
    out[w, i] = a[w, i] - b[w, i]


@wp.kernel
def accum_cols(a: wp.array2d[Any], out: wp.array2d[Any]):
    w, i = wp.tid()
    out[w, i] = out[w, i] + a[w, i]
