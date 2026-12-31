# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Defines the state container of Kamino."""

from __future__ import annotations

from dataclasses import dataclass

import warp as wp

from .....sim import Model, State
from .bodies import convert_body_com_to_origin, convert_body_origin_to_com
from .size import SizeKamino

###
# Module interface
###

__all__ = [
    "JOINT_MULTIPLIER_ATTRIBUTES",
    "StateKamino",
]


###
# Types
###


@dataclass
class StateKamino:
    """
    Represents the time-varying state of a :class:`ModelKamino` in a simulation.

    The :class:`StateKamino` object holds all dynamic quantities that change over time during
    simulation, such as rigid body poses, twists, and wrenches, as well as joint coordinates,
    velocities, and constraint forces.

    :class:`StateKamino` objects are typically created via :meth:`kamino.ModelKamino.state()`
    and are used to store and update the simulation's current configuration and derived data.

    For constrained rigid multi-body system, the state is defined formally using either:
    1. maximal-coordinates, as the absolute poses and twists of all bodies expressed in world coordinates, or
    2. minimal-coordinates, as the joint coordinates and velocities along with the
       pose and twist of a base body when it is a so-called "floating-base" system.

    In Kamino, we formally adopt the maximal-coordinate formulation in order to compute the physics of the
    system, but we are also interested in the state of the joints for the purposes of control and analysis.

    Thus, this container incorporates the data of both representations, and in addition also includes the per-body
    total (i.e. net) wrenches expressed in world coordinates, as well as the joint constraint forces. Thus, it
    provides a complete description of the dynamic state of the constrained rigid multi-body system.

    We adopt the following notational conventions for the state attributes:
    - Generalized coordinates, whether maximal or minimal, are universally denoted by ``q``
    - Generalized velocities for bodies are denoted by ``u`` since they are twists
    - Generalized velocities for joints are denoted by ``dq`` since they are time-derivatives of ``q``
    - Wrenches (forces + torques) are denoted by ``w``
    - Constraint forces are denoted by ``lambda`` since they are effectively Lagrange multipliers
    - Subscripts ``_i`` denote body-indexed quantities, e.g. :attr:`q_i`, :attr:`u_i`, :attr:`w_i`.
    - Subscripts ``_j`` denote joint-indexed quantities, e.g. :attr:`q_j`, :attr:`dq_j`, :attr:`lambda_kin_j`.
    """

    ###
    # Attributes
    ###

    q_i: wp.array[wp.transformf] | None = None
    """
    Array of absolute body CoM poses expressed in world coordinates.
    Each element is a 7D transform consisting of a 3D position + 4D unit quaternion.
    Shape of ``(num_bodies,)``.
    """

    u_i: wp.array[wp.spatial_vectorf] | None = None
    """
    Array of absolute body CoM twists expressed in world coordinates.
    Each element is a 6D vector comprising a 3D linear + 3D angular components.
    Shape of ``(num_bodies,)``.
    """

    w_i: wp.array[wp.spatial_vectorf] | None = None
    """
    Array of total body CoM wrenches expressed in world coordinates.
    Each element is a 6D vector comprising a 3D linear + 3D angular components.
    Shape of ``(num_bodies,)``.
    """

    w_i_e: wp.array[wp.spatial_vectorf] | None = None
    """
    Array of external body CoM wrenches expressed in world coordinates.
    Each element is a 6D vector comprising a 3D linear + 3D angular components.
    Shape of ``(num_bodies,)``.
    """

    q_j: wp.array[wp.float32] | None = None
    """
    Array of generalized joint coordinates.
    Shape of ``(sum_of_num_joint_coords,)``.
    """

    q_j_p: wp.array[wp.float32] | None = None
    """
    Array of previous generalized joint coordinates.
    Shape of ``(sum_of_num_joint_coords,)``.
    """

    dq_j: wp.array[wp.float32] | None = None
    """
    Array of generalized joint velocities.
    Shape of ``(sum_of_num_joint_dofs,)``.
    """

    lambda_kin_j: wp.array[wp.float32] | None = None
    """
    Array of generalized joint kinematic constraint forces [N or N·m], one entry per
    joint constraint. Joints without kinematic constraint rows hold zero.
    Shape of ``(sum_of_num_joint_constraints,)``.
    """

    lambda_dyn_j: wp.array[wp.float32] | None = None
    """
    Array of generalized joint dynamic constraint forces [N or N·m], one entry per
    joint DoF. Each DoF has at most one dynamic constraint; DoFs without one hold zero.
    Shape of ``(sum_of_num_joint_dofs,)``.
    """

    lambda_f_j: wp.array[wp.float32] | None = None
    """
    Array of generalized joint Coulomb friction constraint forces [N or N·m], one entry
    per joint DoF. Each DoF has at most one friction constraint; DoFs without one hold zero.
    Shape of ``(sum_of_num_joint_dofs,)``.
    """

    lambda_tau_j: wp.array[wp.float32] | None = None
    """
    Array of generalized joint effort limited actuator constraint forces [N or N·m], one
    entry per joint DoF. Each DoF has at most one effort-limit constraint; DoFs without one
    hold zero. Shape of ``(sum_of_num_joint_dofs,)``.
    """

    ###
    # Operations
    ###

    def copy_to(self, other: StateKamino) -> None:
        """
        Copy the current data to another :class:`StateKamino` object.

        Args:
            other: The target :class:`StateKamino` object to copy data into.
        """
        if other is None:
            raise ValueError("A StateKamino instance must be provided to copy to.")
        if not isinstance(other, StateKamino):
            raise TypeError(f"Expected state of type StateKamino, but got {type(other)}.")

        other.copy_from(self)

    def copy_from(self, other: StateKamino) -> None:
        """
        Copy the data from another :class:`StateKamino` object into the current.

        Args:
            other: The source :class:`StateKamino` object to copy data from.
        """
        if other is None:
            raise ValueError("A StateKamino instance must be provided to copy from.")
        if not isinstance(other, StateKamino):
            raise TypeError(f"Expected state of type StateKamino, but got {type(other)}.")
        if self.q_i is None or other.q_i is None:
            raise ValueError("Error copying from/to uninitialized StateKamino")

        wp.copy(self.q_i, other.q_i)
        wp.copy(self.u_i, other.u_i)
        wp.copy(self.w_i, other.w_i)
        wp.copy(self.w_i_e, other.w_i_e)
        wp.copy(self.q_j, other.q_j)
        wp.copy(self.q_j_p, other.q_j_p)
        wp.copy(self.dq_j, other.dq_j)
        wp.copy(self.lambda_kin_j, other.lambda_kin_j)
        wp.copy(self.lambda_dyn_j, other.lambda_dyn_j)
        wp.copy(self.lambda_f_j, other.lambda_f_j)
        wp.copy(self.lambda_tau_j, other.lambda_tau_j)

    def convert_to_body_com_state(
        self,
        model: Model,
        world_mask: wp.array[wp.bool] | None = None,
        body_wid: wp.array[wp.int32] | None = None,
    ) -> None:
        """
        Convert the body-frame state to body center-of-mass (CoM)
        state using the provided body center-of-mass offsets.

        Args:
            model: The model container holding the time-invariant parameters of the simulation.
            world_mask: Optional per-world mask selecting which worlds to process.
            body_wid: Body-to-world index mapping, required when ``world_mask`` is given.
        """
        # Ensure the model is valid
        if model is None:
            raise ValueError("Model must be provided to convert to body CoM state.")
        if not isinstance(model, Model):
            raise TypeError(f"Expected model of type Model, but got {type(model)}.")
        if model.body_com is None:
            raise ValueError("Model must have body_com defined to convert to body CoM state.")

        convert_body_origin_to_com(
            body_com=model.body_com,
            body_q=self.q_i,
            body_q_com=self.q_i,
            body_wid=body_wid,
            world_mask=world_mask,
        )

    def convert_to_body_frame_state(
        self,
        model: Model,
        world_mask: wp.array[wp.bool] | None = None,
        body_wid: wp.array[wp.int32] | None = None,
    ) -> None:
        """
        Convert the body center-of-mass (CoM) state to body-frame
        state using the provided body center-of-mass offsets.

        Args:
            model: The model container holding the time-invariant parameters of the simulation.
            world_mask: Optional per-world mask selecting which worlds to process.
            body_wid: Body-to-world index mapping, required when ``world_mask`` is given.
        """
        # Ensure the model is valid
        if model is None:
            raise ValueError("Model must be provided to convert to body CoM state.")
        if not isinstance(model, Model):
            raise TypeError(f"Expected model of type Model, but got {type(model)}.")
        if model.body_com is None:
            raise ValueError("Model must have body_com defined to convert to body CoM state.")

        convert_body_com_to_origin(
            body_com=model.body_com,
            body_q_com=self.q_i,
            body_q=self.q_i,
            body_wid=body_wid,
            world_mask=world_mask,
        )

    @staticmethod
    def from_newton(
        size: SizeKamino,
        model: Model,
        state: State,
        initialize_state_prev: bool = False,
        convert_to_com_frame: bool = False,
    ) -> StateKamino:
        """
        Constructs a :class:`kamino.StateKamino` object from a :class:`newton.State` object.

        This operation serves only as an adaptor-like constructor to interface a
        :class:`newton.State`, effectively creating an alias without copying data.

        Args:
            size: Kamino size metadata for the model.
            model: The source Newton model.
            state: The source :class:`newton.State` object to be adapted.
            initialize_state_prev: If True, initialize ``joint_q_prev`` to match the current ``joint_q``.
            convert_to_com_frame: If True, convert body poses to local center-of-mass frames.

        Returns:
            A :class:`StateKamino` object that aliases the data of the input :class:`newton.State`.

        Raises:
            RuntimeError: If ``state`` lacks a Kamino state attribute during graph capture.
        """
        # Ensure the state is valid
        if state is None:
            raise ValueError("A State instance must be provided to convert to StateKamino.")
        if not isinstance(state, State):
            raise TypeError(f"Expected state of type State, but got {type(state)}.")

        # Retrieve the device of the state container
        device = None
        if state.body_q is not None:
            device = state.body_q.device
        elif state.joint_q is not None:
            device = state.joint_q.device
        else:
            raise ValueError("State must have at least body_q or joint_q defined to determine device for StateKamino.")

        # If the state contains the Kamino-specific `body_f_total` custom attribute,
        # capture a reference to it; otherwise, create a new array for it.
        if hasattr(state, "body_f_total"):
            body_f_total = state.body_f_total
        else:
            _raise_if_capturing_allocation("body_f_total", state.body_f.size, device)
            body_f_total = wp.zeros_like(state.body_f)
            state.body_f_total = body_f_total

        # If the state contains the Kamino-specific `joint_q_prev` custom attribute,
        # capture a reference to it; otherwise, create a new array for it.
        if hasattr(state, "joint_q_prev"):
            joint_q_prev = state.joint_q_prev
        else:
            _raise_if_capturing_allocation("joint_q_prev", state.joint_q.size, device)
            joint_q_prev = wp.clone(state.joint_q)
            state.joint_q_prev = joint_q_prev

        # If the state contains the Kamino-specific `joint_lambdas` custom attribute,
        # capture a reference to it; otherwise, create a new array for it.
        # The attribute has JOINT_CONSTRAINT frequency, so it also has entries for joints without constraint rows.
        if (
            hasattr(state, "joint_lambdas")
            and state.joint_lambdas is not None
            and state.joint_lambdas.shape == (size.sum_of_num_joint_constraints,)
        ):
            lambda_kin_j = state.joint_lambdas
        else:
            _raise_if_capturing_allocation("joint_lambdas", size.sum_of_num_joint_constraints, device)
            lambda_kin_j = wp.zeros(shape=(size.sum_of_num_joint_constraints,), dtype=wp.float32, device=device)
            state.joint_lambdas = lambda_kin_j

        # Per-DoF multipliers for the joint dynamic, friction, and effort-limit constraints
        lambda_dyn_j, lambda_f_j, lambda_tau_j = _joint_multiplier_dofs(model, state)

        # Optionally initialize the `joint_q_prev` array to match the current `joint_q`
        if initialize_state_prev:
            wp.copy(joint_q_prev, state.joint_q)

        # Create a new StateKamino object, aliasing the relevant data from the input newton.State
        state_kamino = StateKamino(
            q_i=state.body_q,
            u_i=state.body_qd.view(dtype=wp.spatial_vectorf),
            w_i=body_f_total.view(dtype=wp.spatial_vectorf),
            w_i_e=state.body_f.view(dtype=wp.spatial_vectorf),
            q_j=state.joint_q,
            q_j_p=joint_q_prev,
            dq_j=state.joint_qd,
            lambda_kin_j=lambda_kin_j,
            lambda_dyn_j=lambda_dyn_j,
            lambda_f_j=lambda_f_j,
            lambda_tau_j=lambda_tau_j,
        )

        # Optionally convert body poses to CoM frame
        if convert_to_com_frame:
            state_kamino.convert_to_body_com_state(model)

        # Return the StateKamino object, aliasing the
        # relevant data from the input newton.State
        return state_kamino

    @staticmethod
    def to_newton(model: Model, state: StateKamino, convert_to_body_frame: bool = False) -> State:
        """
        Constructs a :class:`newton.State` object from a :class:`kamino.StateKamino` object.

        This operation serves only as an adaptor-like constructor to interface a
        :class:`kamino.StateKamino`, effectively creating an alias without copying data.

        Args:
            model: The Newton model associated with the state.
            state: The source :class:`StateKamino` object to be adapted.
            convert_to_body_frame: If True, convert body poses to body-local frames.

        Returns:
            A :class:`newton.State` object that aliases the data of the input :class:`StateKamino`.
        """
        # Ensure the model is valid
        if model is None:
            raise ValueError("A Model instance must be provided to convert to StateKamino.")
        if not isinstance(model, Model):
            raise TypeError(f"Expected model of type Model, but got {type(model)}.")

        # Ensure the state is valid
        if state is None:
            raise ValueError("A StateKamino instance must be provided to convert to State.")
        if not isinstance(state, StateKamino):
            raise TypeError(f"Expected state of type StateKamino, but got {type(state)}.")

        # Optionally convert body poses to body frame
        if convert_to_body_frame:
            state.convert_to_body_frame_state(model)

        # Create a new State object, aliasing the relevant
        # data from the input kamino.StateKamino
        state_newton = State()
        state_newton.body_q = state.q_i
        state_newton.body_qd = state.u_i.view(dtype=wp.spatial_vectorf)
        state_newton.body_f = state.w_i_e.view(dtype=wp.spatial_vectorf)
        state_newton.joint_q = state.q_j
        state_newton.joint_qd = state.dq_j

        # Add Kamino-specific custom attributes to the newton.State object
        state_newton.body_f_total = state.w_i.view(dtype=wp.spatial_vectorf)
        state_newton.joint_q_prev = state.q_j_p
        state_newton.joint_lambdas = state.lambda_kin_j
        state_newton.joint_lambdas_dyn = state.lambda_dyn_j
        state_newton.joint_lambdas_f = state.lambda_f_j
        state_newton.joint_lambdas_tau = state.lambda_tau_j

        # Return the new newton.State object
        return state_newton


###
# State attribute allocation
###


def _raise_if_capturing_allocation(name: str, size: int, device: wp.Device) -> None:
    """Raise if the state attribute ``name`` would be allocated during graph capture.

    Such an array is freed with the graph and cleared by every replay, which discards the warm start.
    Empty arrays are safe: they allocate nothing, and models do not store attributes without rows.
    """
    if size > 0 and device.is_capturing:
        raise RuntimeError(
            f"SolverKamino state attribute '{name}' must be allocated before graph capture. "
            "Call SolverKamino.register_custom_attributes() on the builder before finalizing the model, "
            "or run one uncaptured solver step before capture."
        )


###
# Joint multiplier attributes
###

JOINT_MULTIPLIER_ATTRIBUTES = ("joint_lambdas_dyn", "joint_lambdas_f", "joint_lambdas_tau")
"""Newton state attributes that hold the per-DoF dynamic, friction, and effort-limit multipliers."""


def _joint_multiplier_dofs(model: Model, state: State) -> tuple[wp.array, ...]:
    """Return the per-DoF multiplier arrays of ``state``, allocating any that are missing.

    The arrays are allocated by :meth:`newton.Model.state` when the attributes are registered
    through :meth:`SolverKamino.register_custom_attributes`. Otherwise they are allocated here,
    which raises :class:`RuntimeError` during graph capture.
    """
    arrays = []
    for name in JOINT_MULTIPLIER_ATTRIBUTES:
        array = getattr(state, name, None)
        if not isinstance(array, wp.array) or array.shape != (model.joint_dof_count,):
            _raise_if_capturing_allocation(name, model.joint_dof_count, model.device)
            array = wp.zeros(shape=(model.joint_dof_count,), dtype=wp.float32, device=model.device)
            setattr(state, name, array)
        arrays.append(array)
    return tuple(arrays)
