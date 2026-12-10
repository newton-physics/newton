# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""
Utilities for constructing test problem containers and data.
"""

import logging
import math
from collections.abc import Callable

import numpy as np
import warp as wp

from newton import CollisionPipeline, ModelBuilder
from newton._src.sim.collide import _estimate_rigid_contact_max
from newton._src.solvers.kamino._src.core.bodies import convert_body_com_to_origin, update_body_inertias
from newton._src.solvers.kamino._src.core.data import DataKamino
from newton._src.solvers.kamino._src.core.math import quat_exp
from newton._src.solvers.kamino._src.core.model import ModelKamino
from newton._src.solvers.kamino._src.core.state import StateKamino
from newton._src.solvers.kamino._src.geometry.contacts import ContactsKamino, convert_contacts_newton_to_kamino
from newton._src.solvers.kamino._src.kinematics.constraints import (
    make_unilateral_constraints_info,
    update_constraints_info,
)
from newton._src.solvers.kamino._src.kinematics.jacobians import (
    DenseSystemJacobians,
    SparseSystemJacobians,
    SystemJacobiansType,
)
from newton._src.solvers.kamino._src.kinematics.joints import compute_joints_data
from newton._src.solvers.kamino._src.kinematics.limits import LimitsKamino
from newton._src.solvers.kamino._src.linalg.core import DenseSquareMultiLinearInfo
from newton._src.solvers.kamino.solver_kamino import _world_contact_capacity
from newton.tests.utils.basics import build_boxes_fourbar, make_basics_heterogeneous_builder

from .print import (
    debug_print_data_info,
    debug_print_model_constraint_info,
)

logger = logging.getLogger(__name__)

###
# Module interface
###

__all__ = [
    "NewtonContactDetector",
    "make_containers",
    "make_dense_matrix_storage",
    "make_generalized_mass_matrices",
    "make_inverse_generalized_mass_matrices",
    "make_row_storage",
    "make_test_problem",
    "make_test_problem_fourbar",
    "update_containers",
]


###
# Module configs
###

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})


def make_dense_matrix_storage(
    info: DenseSquareMultiLinearInfo, matrices: list[np.ndarray], fill_value: float = 0.0
) -> np.ndarray:
    """Pack each active matrix into its padded storage row."""
    storage = np.full(info.matrix_shape, fill_value, dtype=np.float32)
    for block, matrix in enumerate(matrices):
        storage[block, : matrix.size] = matrix.ravel()
    return storage


def make_row_storage(flat: np.ndarray, offsets: list[int] | np.ndarray, sizes: list[int] | np.ndarray) -> np.ndarray:
    """Copy flat per-block matrix data into one zero-padded row per block."""
    sizes = np.asarray(sizes, dtype=np.int64)
    rows = np.zeros((sizes.size, max(1, int(sizes.max(initial=0)))), dtype=np.asarray(flat).dtype)
    for block, (offset, size) in enumerate(zip(offsets, sizes, strict=True)):
        rows[block, :size] = flat[offset : offset + size]
    return rows


###
# NumPy Reference Data Generators
###


def make_generalized_mass_matrices(model: ModelKamino, data: DataKamino) -> list[np.ndarray]:
    # Extract the masses and inertias as numpy arrays
    m_i = model.bodies.m_i.numpy()
    I_i = data.bodies.I_i.numpy()

    # Initialize a list to hold the generalized mass matrices
    M_np: list[np.ndarray] = []

    # Iterate over each world in the model and construct the generalized mass matrix
    num_worlds = model.info.num_worlds
    bodies_offset = model.info.bodies_offset.numpy().tolist()
    for w in range(num_worlds):
        bio = bodies_offset[w]
        nb = bodies_offset[w + 1] - bio
        M = np.zeros((6 * nb, 6 * nb), dtype=np.float32)
        for i in range(nb):
            start = 6 * i
            M[start : start + 3, start : start + 3] = m_i[bio + i] * np.eye(3)  # Linear part
            M[start + 3 : start + 6, start + 3 : start + 6] = I_i[bio + i]  # Angular part
        M_np.append(M)

    # Return the list of generalized mass matrices
    return M_np


def make_inverse_generalized_mass_matrices(model: ModelKamino, data: DataKamino) -> list[np.ndarray]:
    # Extract the inverse masses and inertias as numpy arrays
    inv_m_i = model.bodies.inv_m_i.numpy()
    inv_I_i = data.bodies.inv_I_i.numpy()

    # Initialize a list to hold the inverse generalized mass matrices
    invM_np: list[np.ndarray] = []

    # Iterate over each world in the model and construct the inverse generalized mass matrix
    num_worlds = model.info.num_worlds
    bodies_offset = model.info.bodies_offset.numpy().tolist()
    for w in range(num_worlds):
        bio = bodies_offset[w]
        nb = bodies_offset[w + 1] - bio
        invM = np.zeros((6 * nb, 6 * nb), dtype=np.float32)
        for i in range(nb):
            start = 6 * i
            invM[start : start + 3, start : start + 3] = inv_m_i[bio + i] * np.eye(3)  # Linear part
            invM[start + 3 : start + 6, start + 3 : start + 6] = inv_I_i[bio + i]  # Angular part
        invM_np.append(invM)

    # Return the list of inverse generalized mass matrices
    return invM_np


###
# Test Problem Scaffolding
###


class NewtonContactDetector:
    """Detects Kamino contacts with a Newton :class:`CollisionPipeline` at the body poses of a :class:`DataKamino`.

    Args:
        model: The Kamino model, converted from a Newton model.
        max_world_contacts: Per-world contact capacity. If ``0``, it is estimated from the geometry.
            If the model admits no contacts, :attr:`contacts` is ``None``.
    """

    def __init__(self, model: ModelKamino, max_world_contacts: int = 0):
        self.model = model
        self._state = model._model.state()

        # Allocate the Kamino contacts
        if max_world_contacts > 0:
            world_max_contacts = [max_world_contacts] * model.size.num_worlds
        else:
            world_max_contacts = _world_contact_capacity(
                model._model, None, "estimate", _estimate_rigid_contact_max(model._model)
            )
        self.contacts = None
        self.pipeline = None
        if sum(world_max_contacts) == 0:
            return
        self.contacts = ContactsKamino(capacity=world_max_contacts, device=model.device)

        # Allocate the Newton pipeline to match the Kamino capacity
        self.pipeline = CollisionPipeline(model._model, rigid_contact_max=sum(world_max_contacts))
        self.contacts_newton = self.pipeline.contacts()

    def collide(self, data: DataKamino, contacts: ContactsKamino | None = None):
        if self.pipeline is None:
            return
        contacts = self.contacts if contacts is None else contacts
        convert_body_com_to_origin(
            body_com=self.model.bodies.i_r_com_i, body_q_com=data.bodies.q_i, body_q=self._state.body_q
        )
        self.pipeline.collide(self._state, self.contacts_newton)
        convert_contacts_newton_to_kamino(self.model._model, self._state, self.contacts_newton, contacts)


def make_containers(
    model: ModelKamino,
    max_world_contacts: int = 0,
    sparse: bool = True,
    dt: float = 0.001,
) -> tuple[ModelKamino, DataKamino, StateKamino, LimitsKamino, NewtonContactDetector, SystemJacobiansType]:
    # Configure model time-steps
    model.time.dt.fill_(wp.float32(dt))
    model.time.inv_dt.fill_(wp.float32(1.0 / dt))

    # Create a data and state container
    data = model.data()
    state = model.state()

    # Create the limits container
    limits = LimitsKamino(model=model)

    # Create the collision detector
    detector = NewtonContactDetector(model=model, max_world_contacts=max_world_contacts)

    # Construct the unilateral constraints members in the model info
    make_unilateral_constraints_info(model, data, limits, detector.contacts)

    # Create the Jacobians container
    if sparse:
        jacobians = SparseSystemJacobians(model=model, limits=limits, contacts=detector.contacts)
    else:
        jacobians = DenseSystemJacobians(model=model, limits=limits, contacts=detector.contacts)

    # Return the model, data, detector, and jacobians
    return model, data, state, limits, detector, jacobians


def update_containers(
    model: ModelKamino,
    data: DataKamino,
    state: StateKamino,
    limits: LimitsKamino | None = None,
    detector: NewtonContactDetector | None = None,
    jacobians: SystemJacobiansType | None = None,
):
    # Update body inertias according to the current state of the bodies
    update_body_inertias(model=model.bodies, data=data.bodies)
    wp.synchronize()

    # Update joint states according to the state of the bodies
    compute_joints_data(model=model, data=data, q_j_p=wp.zeros_like(data.joints.q_j))
    wp.synchronize()

    # Run joint-limit detection to generate active limits
    if limits is not None:
        limits.detect(q_j=data.joints.q_j)
        wp.synchronize()

    # Run collision detection to generate active contacts
    if detector is not None:
        detector.collide(data)
        wp.synchronize()

    # Update the constraint state info
    update_constraints_info(model=model, data=data)
    wp.synchronize()

    # Build the dense system Jacobians
    if jacobians is not None:
        ldata = limits.data if limits is not None else None
        cdata = detector.contacts.data if detector is not None and detector.contacts is not None else None
        jacobians.build(model=model, data=data, limits=ldata, contacts=cdata)
        wp.synchronize()


def make_test_problem(
    model: ModelKamino,
    set_state_fn: Callable[[ModelKamino, DataKamino], None] | None = None,
    max_world_contacts: int = 12,
    with_limits: bool = False,
    with_contacts: bool = False,
    dt: float = 0.001,
) -> tuple[ModelKamino, DataKamino, StateKamino, LimitsKamino | None, ContactsKamino | None]:
    # Configure model time-steps
    model.time.dt.fill_(wp.float32(dt))
    model.time.inv_dt.fill_(wp.float32(1.0 / dt))

    # Create a model state container
    data = model.data()
    state = model.state()

    # Construct and allocate the limits container
    limits = None
    if with_limits:
        limits = LimitsKamino(model=model)

    # Create the collision detector
    contacts = None
    if with_contacts:
        detector = NewtonContactDetector(model=model, max_world_contacts=max_world_contacts)
        contacts = detector.contacts

    # Create the constraints info
    make_unilateral_constraints_info(
        model=model,
        data=data,
        limits=limits,
        contacts=contacts,
    )
    logger.debug("")  # Add a newline for better readability
    debug_print_model_constraint_info(model)
    debug_print_data_info(data)
    logger.debug("\n")  # Add a newline for better readability

    # If a set-state callback is provided, perturb the system to potentially trigger
    # joint limits and contacts to become active.
    if set_state_fn is not None:
        set_state_fn(model=model, data=data)
    if logger.isEnabledFor(logging.DEBUG):
        wp.synchronize()
        logger.debug("data.bodies.q_i:\n %s", data.bodies.q_i)
        logger.debug("data.bodies.u_i:\n\n %s", data.bodies.u_i)

    # Compute the joints state
    compute_joints_data(model=model, data=data, q_j_p=wp.zeros_like(data.joints.q_j))
    if logger.isEnabledFor(logging.DEBUG):
        wp.synchronize()
        logger.debug("data.joints.p_j:\n %s", data.joints.p_j)
        logger.debug("data.joints.r_j:\n %s", data.joints.r_j)
        logger.debug("data.joints.dr_j:\n %s", data.joints.dr_j)
        logger.debug("data.joints.q_j:\n %s", data.joints.q_j)
        logger.debug("data.joints.dq_j:\n\n %s", data.joints.dq_j)

    # Run limit detection to generate active limits
    if with_limits:
        limits.detect(q_j=data.joints.q_j)
        if logger.isEnabledFor(logging.DEBUG):
            wp.synchronize()
            logger.debug("limits.world_active_limits: %s", limits.world_active_limits)
            logger.debug("data.info.num_limits: %s\n\n", data.info.num_limits)

    # Run collision detection to generate active contacts
    if with_contacts:
        detector.collide(data)
        if logger.isEnabledFor(logging.DEBUG):
            wp.synchronize()
            logger.debug("contacts.world_active_contacts: %s", detector.contacts.world_active_contacts)
            logger.debug("data.info.num_contacts: %s\n\n", data.info.num_contacts)

    # Update the constraints info
    update_constraints_info(model=model, data=data)
    logger.debug("")  # Add a newline for better readability
    debug_print_data_info(data)
    logger.debug("\n")  # Add a newline for better readability
    wp.synchronize()

    # Return the problem data containers
    return model, data, state, limits, contacts


def make_constraint_multiplier_arrays(model: ModelKamino) -> tuple[wp.array, wp.array]:
    with wp.ScopedDevice(model.device):
        lambdas = wp.zeros(model.size.sum_of_max_total_cts, dtype=wp.float32)
    return model.info.total_cts_offset, lambdas


###
# Fourbar
#
# Generates a problem using basics.boxes_fourbar model with a specific
# state configuration that induces active joint limits and contacts.
###

Q_X_J = 0.3 * math.pi
THETA_Y_J = 0.0
THETA_Z_J = 0.0
J_DR_J = wp.vec3f(0.0)
J_DV_J = wp.vec3f(0.0)
J_DOMEGA_J = wp.vec3f(0.0)


@wp.kernel
def _set_fourbar_body_states(
    model_joint_bid_B: wp.array[wp.int32],
    model_joint_bid_F: wp.array[wp.int32],
    model_joint_B_r_Bj: wp.array[wp.vec3f],
    model_joint_F_r_Fj: wp.array[wp.vec3f],
    model_joint_X_Bj: wp.array[wp.mat33f],
    model_joint_X_Fj: wp.array[wp.mat33f],
    state_body_q_i: wp.array[wp.transformf],
    state_body_u_i: wp.array[wp.spatial_vectorf],
):
    """
    Set the state of the bodies to a certain values in order to check computations of joint states.
    """
    # Retrieve the thread index as the joint index
    jid = wp.tid()

    # Retrieve the joint parameters
    bid_B = model_joint_bid_B[jid]
    bid_F = model_joint_bid_F[jid]
    B_r_Bj = model_joint_B_r_Bj[jid]
    F_r_Fj = model_joint_F_r_Fj[jid]
    X_Bj = model_joint_X_Bj[jid]
    X_Fj = model_joint_X_Fj[jid]

    # Retrieve the current state of the Base body
    p_B = state_body_q_i[bid_B]
    u_B = state_body_u_i[bid_B]

    # Extract the position and orientation of the Base body
    r_B = wp.transform_get_translation(p_B)
    q_B = wp.transform_get_rotation(p_B)
    R_B = wp.quat_to_matrix(q_B)

    # Extract the linear and angular velocity of the Base body
    v_B = wp.spatial_top(u_B)
    omega_B = wp.spatial_bottom(u_B)

    # Define the joint rotation offset
    q_x_j = Q_X_J * wp.pow(-1.0, float(jid))  # Alternate sign for each joint
    theta_y_j = THETA_Y_J
    theta_z_j = THETA_Z_J
    j_dR_j = wp.vec3f(q_x_j, theta_y_j, theta_z_j)  # Joint offset as rotation vector
    q_jq = quat_exp(j_dR_j)  # Joint offset as rotation quaternion
    R_jq = wp.quat_to_matrix(q_jq)  # Joint offset as rotation matrix

    # Define the joint translation offset
    j_dr_j = J_DR_J

    # Define the joint twist offset
    j_dv_j = J_DV_J
    j_domega_j = J_DOMEGA_J

    # Follower body rotation via the Base and joint frames
    R_B_X_j = R_B @ X_Bj
    R_F_new = R_B_X_j @ R_jq @ wp.transpose(X_Fj)
    q_F_new = wp.quat_from_matrix(R_F_new)

    # Follower body position via the Base and joint frames
    r_Fj = R_F_new @ F_r_Fj
    r_F_new = r_B + R_B @ B_r_Bj + R_B_X_j @ j_dr_j - r_Fj

    # Follower body twist via the Base and joint frames
    r_Bj = R_B @ B_r_Bj
    r_Fj = R_F_new @ F_r_Fj
    omega_F_new = R_B_X_j @ j_domega_j + omega_B
    v_F_new = R_B_X_j @ j_dv_j + v_B + wp.cross(omega_B, r_Bj) - wp.cross(omega_F_new, r_Fj)

    # Offset the pose of the body by a fixed amount
    state_body_q_i[bid_F] = wp.transformation(r_F_new, q_F_new, dtype=wp.float32)
    state_body_u_i[bid_F] = wp.spatial_vectorf(*v_F_new, *omega_F_new)


def set_fourbar_body_states(model: ModelKamino, data: DataKamino):
    wp.launch(
        _set_fourbar_body_states,
        dim=3,  # Set to three because we only need to set the first three joints
        inputs=[
            model.joints.bid_B,
            model.joints.bid_F,
            model.joints.B_r_Bj,
            model.joints.F_r_Fj,
            model.joints.X_Bj,
            model.joints.X_Fj,
            data.bodies.q_i,
            data.bodies.u_i,
        ],
        device=model.device,
    )


def make_test_problem_fourbar(
    device: wp.DeviceLike = None,
    max_world_contacts: int = 12,
    num_worlds: int = 1,
    with_limits: bool = False,
    with_contacts: bool = False,
    with_implicit_joints: bool = True,
) -> tuple[ModelKamino, DataKamino, StateKamino, LimitsKamino | None, ContactsKamino | None]:
    # Define the problem using the public ModelBuilder, then convert to a ModelKamino
    builder = ModelBuilder()
    builder.replicate(
        build_boxes_fourbar(dynamic_joints=with_implicit_joints, implicit_pd=with_implicit_joints),
        copy_count=num_worlds,
    )
    model = ModelKamino.from_newton(builder.finalize(device=device))

    # Generate the problem containers using the model
    return make_test_problem(
        model=model,
        set_state_fn=set_fourbar_body_states,
        max_world_contacts=max_world_contacts,
        with_limits=with_limits,
        with_contacts=with_contacts,
    )


def make_test_problem_heterogeneous(
    device: wp.DeviceLike = None,
    max_world_contacts: int = 12,
    with_limits: bool = False,
    with_contacts: bool = False,
    with_implicit_joints: bool = True,
) -> tuple[ModelKamino, DataKamino, StateKamino, LimitsKamino | None, ContactsKamino | None]:
    # Define the problem using the public ModelBuilder, then convert to a ModelKamino
    builder = make_basics_heterogeneous_builder(
        dynamic_joints=with_implicit_joints,
        implicit_pd=with_implicit_joints,
    )
    model = ModelKamino.from_newton(builder.finalize(device=device))

    # Generate the problem containers using the model
    return make_test_problem(
        model=model,
        max_world_contacts=max_world_contacts,
        with_limits=with_limits,
        with_contacts=with_contacts,
    )
