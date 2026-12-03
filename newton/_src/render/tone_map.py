# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tone mapping of linear radiance into display range for :attr:`ToneMapping.ACES`.

Narkowicz's fit of the ACES filmic curve, ``x (2.51 x + 0.03) / (x (2.43 x + 0.59) + 0.14)`` per channel, which
RTX renderers apply by default; the inverse finds the radiance that displays as a given color, such as the clear
color.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import warp as wp


@wp.func
def _aces_channel(x: wp.float32) -> wp.float32:
    x = wp.max(x, 0.0)
    return wp.min(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 1.0)


@wp.func
def _aces_inverse_channel(y: wp.float32) -> wp.float32:
    # The positive root of (2.51 - 2.43 y) x^2 + (0.03 - 0.59 y) x - 0.14 y = 0.
    y = wp.clamp(y, 0.0, 1.0)
    a = 2.51 - 2.43 * y
    b = 0.03 - 0.59 * y
    return (wp.sqrt(b * b + 0.56 * a * y) - b) / (2.0 * a)


@wp.func
def aces(rgb: wp.vec3f) -> wp.vec3f:
    """Tone map linear radiance into [0, 1]."""
    return wp.vec3f(_aces_channel(rgb[0]), _aces_channel(rgb[1]), _aces_channel(rgb[2]))


@wp.func
def aces_inverse(rgb: wp.vec3f) -> wp.vec3f:
    """The linear radiance :func:`aces` maps to ``rgb`` in [0, 1]."""
    return wp.vec3f(_aces_inverse_channel(rgb[0]), _aces_inverse_channel(rgb[1]), _aces_inverse_channel(rgb[2]))


def aces_inverse_host(rgb: Sequence[float]) -> tuple[float, float, float]:
    """:func:`aces_inverse` on the host."""
    out = []
    for value in rgb:
        y = min(max(float(value), 0.0), 1.0)
        a = 2.51 - 2.43 * y
        b = 0.03 - 0.59 * y
        out.append((math.sqrt(b * b + 0.56 * a * y) - b) / (2.0 * a))
    return out[0], out[1], out[2]
