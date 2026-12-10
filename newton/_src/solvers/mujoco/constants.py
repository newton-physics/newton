# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared constants for Newton's MuJoCo solver integration."""

from __future__ import annotations

_STATIC_COLLISION_PROXY_METADATA = "newton:static_collision_proxy_v1"
"""MJCF text item describing exported world-shape proxies and generated contact pairs."""

_MJCF_PAIR_DEFAULTS = {
    "condim": (3.0,),
    "solref": (0.02, 1.0),
    "solreffriction": (0.0, 0.0),
    "solimp": (0.9, 0.95, 0.001, 0.5, 2.0),
    "margin": (0.0,),
    "gap": (0.0,),
    "friction": (1.0, 1.0, 0.005, 0.0001, 0.0001),
    "adhesion": (0.0,),
}


def _canonical_mjcf_pair(attrib: dict[str, str]) -> dict[str, list[float]]:
    """Resolve a pair's numeric attributes against MuJoCo's implicit defaults."""
    result = {}
    for name, default in _MJCF_PAIR_DEFAULTS.items():
        values = [float(value) for value in attrib.get(name, "").split()]
        result[name] = values + list(default[len(values) :])
    return result


DEFAULT_LIMIT_SOLREF = (0.02, 1.0)
"""MuJoCo's implicit default joint-limit solref pair."""

DEFAULT_LIMIT_SOLREF_DAMPRATIO = DEFAULT_LIMIT_SOLREF[1]
"""MuJoCo's implicit default joint-limit solref damping ratio component."""

DEFAULT_LIMIT_SOLREF_TIMECONST = DEFAULT_LIMIT_SOLREF[0]
"""MuJoCo's implicit default joint-limit solref time-constant component."""

HINGE_CONNECT_HALF_SPAN = 0.05
"""Distance [m] along the hinge axis from a revolute loop joint's anchor to each of its two CONNECT points."""

KINEMATIC_LOCK_INERTIA_RATIO = 1.0e4
"""Armature, relative to a DOF's own inertia (``dof_M0``), that locks kinematic root DOFs while MuJoCo computes its
constants.

Larger ratios make kinematic roots more rigid but slow the convergence of iterative solvers on their weld and
contact rows."""

MJ_MINIMP = 0.0001
"""MuJoCo's minimum constraint impedance."""

MJ_MAXIMP = 0.9999
"""MuJoCo's maximum constraint impedance."""

MJ_MINMU = 1.0e-5
"""MuJoCo's minimum friction coefficient clamp."""

FLOAT64_EPS = 2.220446049250313e-16
"""Double-precision epsilon used by Newton's solver guards."""

SOLREF_MODE_FORCE_SPACE = 0
"""Interpret joint-limit gains as Newton force-space ``joint_limit_ke``/``joint_limit_kd``."""

SOLREF_MODE_RAW = 1
"""Interpret ``mujoco.solreflimit`` as a raw MuJoCo-authored solref value."""

SOLREF_MODE_MJCF_DEFAULT = 2
"""Preserve MuJoCo's implicit joint-limit solref until Newton's generic gains are edited."""
