# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Massless routed tendons for cable-driven mechanisms.

Route geometry follows Müller et al., "Cable Joints" (SCA 2018), using rigid
body contact points such as pulleys, pinholes, and attachments.

Each tendon is an ordered sequence of waypoints on rigid bodies. Between
adjacent waypoints, a unilateral distance constraint enforces the tendon
length. Roller guides update the tangent geometry and can apply finite
capstan slip through their ``mu`` value; high ``mu`` recovers the no-slip
baseline. Pinholes are zero-radius waypoints on a rigid body and transfer rest
length between their adjacent spans subject to the same local capstan tension
ratio. ``mu=0`` gives a frictionless pinhole, while higher ``mu`` increasingly
resists slip through the point.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any

from ..core.types import Vec3


class TendonGuideType(IntEnum):
    """Guide type in a massless tendon route.

    .. experimental::
    """

    ROLLER = 0
    """Cable wraps around the body surface. Attachment point moves to the
    tangent; rest length updated by arc length as the body rotates."""

    ANCHOR = 1
    """Cable is fixed to a body-local point. Material cannot pass through it."""

    PINHOLE = 2
    """Cable passes through a fixed point on the body.

    Attachment follows the body point, while rest length transfers between
    adjacent segments subject to ``mu`` and the local bend angle.
    """


class TendonGuideFlags(IntEnum):
    """Flags controlling tendon-guide routing.

    .. experimental::
    """

    DYNAMIC = 1 << 0
    """Guide activity is updated from the current route geometry."""


@dataclass(frozen=True, kw_only=True)
class TendonGuide:
    """Describe one point or circular guide in an experimental massless tendon route.

    Pass a complete sequence to :meth:`newton.ModelBuilder.add_tendon`. Geometry
    is body-local. The first guide has no incoming segment.

    .. experimental::
    """

    body: int
    """Index of the attached rigid body, or ``-1`` for the world."""
    guide_type: TendonGuideType = TendonGuideType.ANCHOR
    """Anchor, pinhole, or circular roller."""
    radius: float = 0.0
    """Contact radius [m]; must be positive for rollers."""
    orientation: int = 1
    """Winding side, either ``1`` or ``-1``."""
    mu: float = 0.0
    """Nonnegative capstan friction coefficient [dimensionless]."""
    dynamic: bool = False
    """Whether an internal roller can engage and disengage."""
    offset: Vec3 = (0.0, 0.0, 0.0)
    """Anchor point or roller center in the body's local frame [m]."""
    axis: Vec3 = (0.0, 0.0, 1.0)
    """Nonzero cable-plane normal in the body's local frame [dimensionless]."""
    material_length: float = -1.0
    """Initial unstretched length [m] of the incoming segment; negative measures it from the initial pose."""
    custom_attributes: dict[str, Any] | None = None
    """Values of declared TENDON_GUIDE-frequency custom attributes."""
    segment_custom_attributes: dict[str, Any] | None = None
    """Values of declared TENDON_SEGMENT-frequency attributes for the incoming span; empty on the first guide."""
    initial_turns: int | None = None
    """Extra full turns on the forward arc [0, 2π); zero also engages a dynamic roller initially.

    With ``None``, the roller uses its signed short arc and normal engagement rule.
    """
    wrap_split_count: int | None = None
    """Fixed number of elastic arc pieces; zero keeps the wrap rigid. Omit to split by ratio."""
    wrap_split_ratio: float | None = None
    """Target tension ratio between neighboring arc pieces during resizing; finite and greater than one (default 1.65)."""
