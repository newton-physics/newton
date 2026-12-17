# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Actuator models of a fictional actuator vendor for Newton.

Installing this package makes Newton import USD assets that apply ``CustomCascadeControlAPI``:
the entry point in ``pyproject.toml`` lets Newton find :func:`register`, and Newton registers
the USD schemas in ``plugInfo.json`` with USD.
"""

import os

from pxr import Plug

from newton.actuators import ComponentKind, register_actuator_component

from .control_cascade import CustomCascadeControl

__all__ = ["CustomCascadeControl", "register"]


def register() -> None:
    """Register the vendor's USD schemas with USD and their components with Newton.

    Newton calls this through the ``newton.actuators`` entry point. Call it directly, before
    opening a stage, when the package is used without being installed.
    """
    Plug.Registry().RegisterPlugins([os.path.dirname(os.path.abspath(__file__))])
    register_actuator_component("CustomCascadeControlAPI", CustomCascadeControl, ComponentKind.CONTROL)
