# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""
Defines the base class for time-integrators.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import warp as wp

from ..core.control import ControlKamino
from ..core.data import DataKamino
from ..core.model import ModelKamino
from ..core.state import StateKamino
from ..geometry.contacts import ContactsKamino
from ..kinematics.limits import LimitsKamino

###
# Module interface
###

__all__ = ["ContactDetector", "IntegratorBase"]


###
# Module configs
###

wp.set_module_options({"enable_backward": False})


###
# Interfaces
###


class ContactDetector(Protocol):
    """Generates the active contacts at the intermediate body poses held in a :class:`DataKamino`."""

    def collide(self, data: DataKamino, contacts: ContactsKamino) -> None: ...


class IntegratorBase:
    """
    Provides a base class that defines a common interface for time-integrators.

    A time-integrator is responsible for solving the time integration sub-problem to
    render the next state of the system given the current state, control inputs, and
    time-varying inequality constraints induced by joint friction, joint limits, and contacts.
    """

    def __init__(self, model: ModelKamino):
        """
        Initializes the time-integrator with the given :class:`ModelKamino` instance.

        Args:
            model: The model container holding the time-invariant parameters of the system being simulated.
        """
        self._model = model

    ###
    # Operations
    ###

    def integrate(
        self,
        forward: Callable,
        model: ModelKamino,
        data: DataKamino,
        state_in: StateKamino,
        state_out: StateKamino,
        control: ControlKamino,
        limits: LimitsKamino | None = None,
        contacts: ContactsKamino | None = None,
        detector: ContactDetector | None = None,
    ):
        """
        Solves the time integration sub-problem to compute the next state of the system.

        Args:
            forward: An operator that calls the underlying solver for the forward dynamics sub-problem.
            model: The model container holding the time-invariant parameters of the system being simulated.
            data: The data container holding the time-varying parameters of the system being simulated.
            state_in: The state of the system at the current time-step.
            state_out: The state of the system at the next time-step.
            control: The control inputs applied to the system at the current time-step.
            limits: The joint limits of the system at the current time-step.
                If `None`, no joint limits are considered for the current time-step.
            contacts: The set of active contacts of the system at the current time-step.
                If `None`, no contacts are considered for the current time-step.
            detector: The contact detector to use for generating the set of active contacts at the current time-step.
                If `None`, no collision detection is performed for the current time-step,
                and active contacts must be provided via the `contacts` argument.
        """
        raise NotImplementedError("Integrator is an abstract base class")
