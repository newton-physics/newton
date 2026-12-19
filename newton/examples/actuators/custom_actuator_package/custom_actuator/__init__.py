# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Actuator models of a fictional actuator vendor for Newton.

Installing this package makes Newton import USD assets that apply ``CustomCascadeControlAPI``:
the entry point in ``pyproject.toml`` lets Newton find :func:`register`.
"""

from newton.actuators import ComponentKind, register_actuator_component

from .control_cascade import CustomCascadeControl

__all__ = ["CustomCascadeControl", "register"]


def register() -> None:
    """Register the vendor's components with Newton's actuator parser.

    Newton calls this through the ``newton.actuators`` entry point. The parameters of
    ``CustomCascadeControlAPI`` are the actuator prim's attributes in the ``custom:`` namespace.
    """
    register_actuator_component(
        "CustomCascadeControlAPI", CustomCascadeControl, ComponentKind.CONTROL, namespace="custom"
    )
