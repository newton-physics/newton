# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from enum import StrEnum


class OutputSpace(StrEnum):
    """Physical interpretation of a control output or clamping input."""

    EFFORT = "effort"
    """Joint force [N] or torque [N·m], with no explicit motor model."""
    DUTY = "duty"
    """Dimensionless signed duty, converted to voltage by the actuator."""


class FeedbackSpace(StrEnum):
    """Space of the position and velocity an actuator gets for its control."""

    TRANSMISSION = "transmission"
    """Joint or body state from ``sim_state``, which the transmission maps onto the actuator coordinate."""
    ACTUATOR = "actuator"
    """One position and velocity per actuator from ``sim_control``, e.g. a measured rotor speed."""


def _validate_spaces(output_space, clamp_spaces, has_motor):
    """Reject mixed modeling paths before allocating or stepping components."""
    expected = OutputSpace.DUTY if has_motor else OutputSpace.EFFORT
    if OutputSpace(output_space) is not expected:
        raise ValueError(
            "A motor requires a DUTY control; an EFFORT control cannot be combined with a motor"
            if has_motor
            else "A DUTY control requires a motor"
        )
    for space in clamp_spaces:
        if OutputSpace(space) is not expected:
            raise ValueError(
                "A motor accepts only DUTY clamps; EFFORT clamps cannot be combined with a motor"
                if has_motor
                else "A DUTY clamp requires a motor; effort controls accept only EFFORT clamps"
            )
