# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""MuJoCo Warp functions with Newton's tape wrappers, loaded by the local bwd package."""

import inspect as _inspect

import mujoco_warp as _mjw
from mujoco_warp._src import forward as _forward

from . import diff as _diff


def __getattr__(name: str):
    # Keep types, flags and version information owned by the installed backend.
    import mujoco_warp

    return getattr(mujoco_warp, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_mjw)))


# Copy only the public functions. Never rebind a function on the upstream module.
globals().update({name: fn for name, fn in vars(_mjw).items() if not name.startswith("_") and _inspect.isfunction(fn)})


def step(m: _mjw.Model, d: _mjw.Data, d_out: _mjw.Data | None = None):
    """Advance in place or retain the input state for backward by providing d_out."""
    if d_out is not None and d_out is not d:
        from .bwd import copy_state_step  # noqa: PLC0415

        copy_state_step(m, d, d_out)
        d = d_out
    return _forward.step(m, d)


_diff.differentiable(locals())
