# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Data structures for the backward pass."""

import dataclasses
import weakref

import warp as wp
from mujoco_warp._src.types import Data, InverseContext, Model, SolverContext, array, mat66, vec10


class BackwardFields:
    """Fields copied between steps, retained on the tape, or rebuilt during replay.

    Names refer to Data unless a group specifies Data.contact, Data.efc or Model.
    """

    # Step inputs and outputs. A step copies STATE and can share unchanged USER inputs.
    STATE = (
        "time",
        "qpos",
        "qvel",
        "act",
        "qacc_warmstart",
    )
    USER = (
        "ctrl",
        "qfrc_applied",
        "xfrc_applied",
        "mocap_pos",
        "mocap_quat",
    )

    # Copy state that the enabled forward stages may leave unchanged.
    STEP_COPY = (
        "history",
        "plastic",
        "flexvert_lambda",
        "flexvert_conage",
        "eq_active",
        "userdata",
    )

    # Differentiable outputs of forward kinematics.
    POSE = (
        "site_xpos",
        "xpos",
        "xquat",
        "ten_length",
        "ten_J",
        "flexvert_xpos",
        "flexnode_xpos",
    )

    # Retain the solved acceleration and actuator results for each step.
    STEP_SAVED = (
        *STATE,
        *USER,
        *STEP_COPY,
        "qacc",
        "act_dot",
        "actuator_velocity",
        "actuator_force",
        "qfrc_actuator",
        "overflow",
    )

    # Compact tapes also retain dynamics and any required transmission data.
    # io_bwd.compact_fields selects the model-dependent fields.
    DYNAMICS_SAVED = (
        *POSE,
        "xanchor",
        "xaxis",
        "subtree_com",
        "cdof",
        "cvel",
        "M",
        "ne",
        "nf",
        "nl",
        "nefc",
        "nacon",
    )
    TRANSMISSION = (
        "actuator_length",
        "actuator_moment",
        "moment_rownnz",
        "moment_rowadr",
        "moment_colind",
    )

    # Retained Data.contact fields.
    CONTACT_SAVED = (
        "dist",
        "pos",
        "frame",
        "includemargin",
        "friction",
        "dim",
        "geom",
        "efc_address",
        "worldid",
        "geomcollisionid",
    )

    # Data.efc retains row identities and coefficients. Backward can reconstruct
    # the Jacobian and noncontact row values in shared scratch.
    CONSTRAINT_SAVED = (
        "type",
        "id",
        "D",
        "aref",
    )
    STEP_JACOBIAN = (
        "J",
        "J_colind",
        "J_rownnz",
        "J_rowadr",
        "pos",
        "margin",
        "vel",
        "frictionloss",
    )

    # Kinematics replay. Preserve joint frames across a pose refresh and
    # initialize the world body and fixed geoms that kinematics leaves untouched.
    KINEMATICS_SAVED = (
        "xpos",
        "xquat",
        "xanchor",
        "xaxis",
    )
    KINEMATICS_INIT = (
        "xpos",
        "xquat",
        "geom_xpos",
        "geom_xquat",
    )
    KINEMATICS_SCRATCH = (
        *KINEMATICS_SAVED,
        "xipos",
        "xiquat",
        "geom_xpos",
        "geom_xquat",
        "site_xpos",
        "site_xquat",
        "subtree_com",
        "cinert",
        "cdof",
    )

    # Tendon paths and flex vertices use additional attachment poses.
    ATTACHMENT_SAVED = ("mocap_pos", "xipos", "xiquat", "subtree_com", "cdof")
    TENDON_SAVED = ("site_xpos", "geom_xpos", "geom_xquat")
    FLEX_SAVED = ("flexvert_xpos", "flexnode_xpos")
    TENDON_SCRATCH = ("ten_length", "ten_J", "ten_wrapnum", "ten_wrapadr", "wrap_obj", "wrap_xpos")
    FLEX_SCRATCH = (
        "flexnode_xpos",
        "flexvert_xpos",
        "flexedge_J",
        "flexedge_length",
        "flexedge_velocity",
        "face_xpos",
        "face_quat",
        "flex_hessian_valid",
    )

    FLEX_MATERIAL = ("flex_friction", "flex_solref", "flex_solimp", "flex_margin")
    FLEX_SMOOTH = (
        "flex_stiffness",
        "flex_bending",
        "flex_damping",
        "flex_edgestiffness",
        "flex_edgedamping",
        "flexedge_length0",
    )

    # When replaying dynamics, callers can retain these results independently.
    STEP_OPTIONAL = (
        "M",
        "crb",
        "cvel",
        "cdof_dot",
        "nacon",
        *KINEMATICS_SCRATCH,
    )

    # Sleeping bodies retain the last computed value of skipped stages.
    SLEEP = (
        "ntree_awake",
        "nbody_awake",
        "nv_awake",
        "tree_asleep",
        *KINEMATICS_SCRATCH,
        "crb",
        "M",
        "tree_awake",
        "body_awake",
        "body_awake_ind",
        "dof_awake_ind",
        "cvel",
        "cdof_dot",
        "qfrc_bias",
        "cacc",
        "cfrc_int",
        "nxn_awake_tp_count",
        "nxn_awake_tp_id",
        "nxn_awake_tp_prefix",
    )

    # Differentiable Model fields in the argument order of the noncontact residual kernel.
    CONSTRAINT_ROW = (
        "jnt_solref",
        "jnt_solimp",
        "dof_solref",
        "dof_solimp",
        "dof_frictionloss",
        "eq_solref",
        "eq_solimp",
    )


@dataclasses.dataclass
class CollisionBackwardContext:
    """Reusable collision feature-recovery and replay workspace.

    Feature and heightfield arrays are empty when their corresponding pair types are absent.
    EPA scratch is allocated only for pair types that require it.
    Flex self-contact recovery reuses the same GJK/EPA buffers after rigid contact replay.

    For analytic heightfield replay, feature[0:2] are support IDs, feature[2] is the shared
    tangent dimension, and feature[3] packs three sampled cylinder IDs in two bits each.

    Attributes:
      normal: refined normal of a non-heightfield convex contact       (naconmax, 3)
      contact_feature: support features; [2] < 0 marks probe failure    (naconmax, 4)
                       capsule/cylinder clips use [2]=cap+1 and [3]=endpoint (-1/-2) or edge (0-15)
      case: packed replay tag, GJK dimension, and sign bits           (naconmax,)
      prism: heightfield simplex points or frozen witnesses, as rows  (naconmax, 3, 3)
      top: top vertices of the contact's heightfield prism, as rows   (naconmax, 3, 3)
      feature: simplex IDs or analytic support metadata               (naconmax, 4)
      direction: convex geom support directions per simplex vertex    (naconmax, 3, 3)
      reference: separation, penetration, or side-case witness vector (naconmax, 3)
      closest_prism: prism vertices of a distinct closest EPA face    (naconmax, 3, 3)
      closest_direction: corresponding convex geom support directions (naconmax, 3, 3)
      closest_feature: corresponding convex geom features             (naconmax, 4)
      epa_vert: vertices in EPA polytope                              (nprobe, nepavert, 3)
      epa_vert_index: vertex indices in EPA polytope                  (nprobe, nepavert)
      epa_face: faces of polytope represented by three indices        (nprobe, nepaface)
      epa_pr: projection of origin on polytope faces                  (nprobe, nepaface, 3)
      epa_norm2: epa_pr * epa_pr                                      (nprobe, nepaface)
      epa_horizon: index pair (i j) of edges on horizon               (nprobe, MJ_MAX_EPAHORIZON)
      probe_count: number of claimed scratch rows                     (1,)
      overflow: overflow bitmask (OverflowType)                       (nworld,)
      gjk_iterations: GJK iteration limit, from opt.ccd_iterations
      epa_iterations: EPA iteration limit, from opt.ccd_iterations
      flex_vertices: temporary element support points                    (nflexcontact * 8, 3)
      flex_feature0: first mesh/element's active support vertex indices   (nflexcontact, 3)
      flex_feature1: second element's active support vertex indices       (nflexcontact, 3)
      flex_weight0: first mesh/element's reference witness barycentrics   (nflexcontact, 4)
      flex_weight1: second element's reference witness barycentrics       (nflexcontact, 4)
      flex_valid: whether flex contact feature recovery succeeded        (nflexcontact,)
    """

    # Non-heightfield convex contact features.
    normal: wp.array[wp.vec3]
    contact_feature: wp.array[wp.vec4i]
    # Heightfield replay features.
    case: wp.array[int]
    prism: wp.array[wp.mat33]
    top: wp.array[wp.mat33]
    feature: wp.array[wp.vec4i]
    direction: wp.array[wp.mat33]
    reference: wp.array[wp.vec3]
    closest_prism: wp.array[wp.mat33]
    closest_direction: wp.array[wp.mat33]
    closest_feature: wp.array[wp.vec4i]
    # GJK/EPA probe scratch.
    epa_vert: wp.array2d[wp.vec3]
    epa_vert_index: wp.array2d[int]
    epa_face: wp.array2d[int]
    epa_pr: wp.array2d[wp.vec3]
    epa_norm2: wp.array2d[float]
    epa_horizon: wp.array2d[int]
    probe_count: wp.array[int]
    overflow: wp.array[int]
    gjk_iterations: int
    epa_iterations: int
    # Triangle self-contact features; GJK/EPA scratch above is shared with rigid contacts.
    flex_vertices: wp.array[wp.vec3]
    flex_feature0: wp.array[wp.vec3i]
    flex_feature1: wp.array[wp.vec3i]
    flex_weight0: wp.array[wp.vec4]
    flex_weight1: wp.array[wp.vec4]
    flex_valid: wp.array[bool]


@dataclasses.dataclass(frozen=True)
class ModelInfo:
    """Model indices shared by backward passes.

    The fused recursive Newton-Euler (RNE) kernel assigns one lane to each joint axis.
    A free joint uses three lanes for its angular and linear motion.

    Attributes:
      m_ref: weak reference to the model that owns the indices
      limitations: parameter gradients unavailable with this mass matrix layout
      actuator: servo id per joint, -1 if unactuated              (njnt,)
      body_dofmask: ancestor DOFs in descending column order      (nbody,)
      free_then_scalar: a leading free joint followed only by hinges or slides
      rne_axis: body id, dof id, qpos address and rotation axis   (nlane, 4)
      rne_parent: previous lane toward the root, -1 if none       (nlane,)
      rne_reduction: source lane for each force reduction round   (nround, nlane)
      rne_shared_rounds: number of rounds read by other lanes
      rne_weldadr: offsets into rne_weldid for each body          (nbody + 1,)
      rne_weldid: moving bodies grouped by their joint body       (nmoving,)
      rne_has_ball: whether the model has ball joints
      rne_multi: whether a body has multiple scalar joints
    """

    m_ref: weakref.ReferenceType[Model]
    limitations: frozenset[str]
    actuator: array("njnt", int) = None
    body_dofmask: array("nbody", wp.uint64) = None
    free_then_scalar: bool = False
    rne_axis: array("*", wp.vec4i) = None
    rne_parent: array("*", int) = None
    rne_reduction: array("*", "*", int) = None
    rne_shared_rounds: int = 0
    rne_weldadr: array("*", int) = None
    rne_weldid: array("*", int) = None
    rne_has_ball: bool = False
    rne_multi: bool = False


@dataclasses.dataclass
class BackwardContext:
    """Workspace for the backward pass.

    Steps with the same model and batch layout share these arrays on a tape. The first
    backward pass allocates the arrays it needs. The gradient update adds adj_qpos - res_qpos
    and adj_qvel - res_qvel. Fused RNE accumulates directly into adj_qpos and adj_qvel.

    Attributes:
      adj_qpos: position cotangent                                (nworld, nq)
      adj_mocap_pos: mocap position cotangent                     (nworld, nmocap, 3)
      adj_mocap_quat: mocap orientation cotangent                 (nworld, nmocap, 4)
      qpos: position scratch for the integration adjoint          (nworld, nq)
      qvel: velocity scratch for the integration adjoint          (nworld, nv)
      adj_qvel: velocity cotangent                                (nworld, nv)
      adj_qacc_step: cotangent of qacc_step                       (nworld, nv)
      adj_qacc: cotangent of the constraint solver acceleration   (nworld, nv)
      adj_dof: free-body rotation cotangent in dof coordinates    (nworld, nv)
      adj_efc_Ma: cotangent of the integration right-hand side    (nworld, nv)
      qacc_delta: qacc - qacc_step                                (nworld, nv)
      qLD: factor of the integration or mass matrix               (nworld, qld_total)
      qLDiagInv: reciprocal diagonal of the factor                (nworld, nv)
      solver_ctx: constraint row or Newton solver workspace
      lam: implicit multiplier from the Hessian solve             (nworld, nv)
      efc_force: constraint force at the recorded acceleration    (nworld, njmax)
      efc_state: constraint state at the recorded acceleration    (nworld, njmax_pad)
      res_qpos: position derivative of the contracted residual    (nworld, nq)
      res_qvel: velocity derivative of the contracted residual    (nworld, nv)
      xpos: replayed body position                                (nworld, nbody, 3)
      xquat: replayed body orientation                            (nworld, nbody, 4)
      xanchor: replayed joint anchor                              (nworld, njnt, 3)
      xaxis: replayed joint axis                                  (nworld, njnt, 3)
      xipos: replayed body center of mass                         (nworld, nbody, 3)
      xiquat: replayed body inertia orientation                   (nworld, nbody, 4)
      geom_xpos: replayed geom position                           (nworld, ngeom, 3)
      geom_xquat: replayed geom orientation                       (nworld, ngeom, 4)
      site_xpos: replayed site position                           (nworld, nsite, 3)
      site_xquat: replayed site orientation                       (nworld, nsite, 4)
      subtree_com: replayed subtree center of mass                (nworld, nbody, 3)
      cinert: replayed body inertia and mass                      (nworld, nbody, 10)
      cdof: replayed dof motion axis                              (nworld, nv, 6)
      adj_cdof: motion axis cotangent                             (nworld, nv, 6)
      adj_cdof_dot: motion axis time derivative cotangent         (nworld, nv, 6)
      adj_cvel: body velocity cotangent                           (nworld, nbody, 6)
      adj_subtree_com: subtree center of mass cotangent           (nworld, nbody, 3)
      adj_xipos: body center of mass cotangent                    (nworld, nbody, 3)
      adj_xiquat: body inertia orientation cotangent              (nworld, nbody, 4)
      ceff: effective origin cotangent for pose projection        (nworld, nbody, 3)
      kinematic_res_dof: pose gradient in dof coordinates         (nworld, nv)
      res_geom_xpos: contact derivative w.r.t. geom position      (nworld, ngeom, 3)
      res_geom_xquat: contact derivative w.r.t. geom orientation  (nworld, ngeom, 4)
      smooth_children: child sums for the com_vel adjoint         (nworld, nbody, 6)
      adj_contact_pos: contact point cotangent                    (naconmax, 3)
      adj_contact_frame: contact frame cotangent                  (naconmax, 3, 3)
      adj_efc_pos: constraint position cotangent                  (nworld, njmax)
      adj_cinert: spatial inertia cotangent from RNE              (nworld, nbody, 10)
      adj_cfrc_body: cotangent of the RNE force on each body      (nworld, nbody, 6)
      ten_length: replayed tendon length                          (nworld, ntendon)
      ten_J: replayed tendon Jacobian                             (nworld, nJten)
      ten_wrapnum: replayed tendon wrap count                     (nworld, ntendon)
      ten_wrapadr: replayed tendon wrap address                   (nworld, ntendon)
      wrap_obj: replayed wrap object ids                          (nworld, nwrap, 2)
      wrap_xpos: replayed wrap points                             (nworld, nwrap, 6)
      flexnode_xpos: replayed flex node position                  (nworld, nflexnode, 3)
      flexvert_xpos: replayed flex vertex position                (nworld, nflexvert, 3)
      flexedge_J: replayed flex edge Jacobian                     (nworld, nJfe)
      flexedge_length: replayed flex edge length                  (nworld, nflexedge)
      flexedge_velocity: replayed flex edge velocity              (nworld, nflexedge)
      face_xpos: replayed flex face positions                     (nworld, nflexface, 9, 3)
      face_quat: replayed flex face orientations                  (nworld, nflexface, 4)
      flex_hessian_valid: validity of the replayed flex Hessian   (nworld, nflex)
      res_ten_length: tendon length residual derivative           (nworld, ntendon)
      res_ten_J: tendon Jacobian residual derivative              (nworld, nJten)
      res_flexvert_xpos: flex vertex contact residual derivative  (nworld, nflexvert, 3)
      collision_ctx: convex and flex contact feature recovery workspace
      layout: model and array layout used to identify compatible steps
      model_info: indices shared by steps of the same model
    """

    adj_qpos: array("nworld", "nq", float) = None
    adj_mocap_pos: array("nworld", "nmocap", wp.vec3) = None
    adj_mocap_quat: array("nworld", "nmocap", wp.quat) = None

    # Integration and implicit solve.
    qpos: array("nworld", "nq", float) = None
    qvel: array("nworld", "nv", float) = None
    adj_qvel: array("nworld", "nv", float) = None
    adj_qacc_step: array("nworld", "nv", float) = None
    adj_qacc: array("nworld", "nv", float) = None
    adj_dof: array("nworld", "nv", float) = None
    adj_efc_Ma: array("nworld", "nv", float) = None
    qacc_delta: array("nworld", "nv", float) = None
    qLD: array("nworld", "qld_total", float) = None
    qLDiagInv: array("nworld", "nv", float) = None
    solver_ctx: SolverContext | InverseContext | None = None
    lam: array("nworld", "nv", float) = None
    efc_force: array("nworld", "njmax", float) = None
    efc_state: array("nworld", "njmax_pad", int) = None
    res_qpos: array("nworld", "nq", float) = None
    res_qvel: array("nworld", "nv", float) = None

    # Only needed when a later call overwrites the step's pose outputs.
    xpos: array("nworld", "nbody", wp.vec3) = None
    xquat: array("nworld", "nbody", wp.quat) = None
    xanchor: array("nworld", "njnt", wp.vec3) = None
    xaxis: array("nworld", "njnt", wp.vec3) = None
    xipos: array("nworld", "nbody", wp.vec3) = None
    xiquat: array("nworld", "nbody", wp.quat) = None
    geom_xpos: array("nworld", "ngeom", wp.vec3) = None
    geom_xquat: array("nworld", "ngeom", wp.quat) = None
    site_xpos: array("nworld", "nsite", wp.vec3) = None
    site_xquat: array("nworld", "nsite", wp.quat) = None
    subtree_com: array("nworld", "nbody", wp.vec3) = None
    cinert: array("nworld", "nbody", vec10) = None
    cdof: array("nworld", "nv", wp.spatial_vector) = None

    # Spatial dynamics and contact geometry.
    adj_cdof: array("nworld", "nv", wp.spatial_vector) = None
    adj_cdof_dot: array("nworld", "nv", wp.spatial_vector) = None
    adj_cvel: array("nworld", "nbody", wp.spatial_vector) = None
    adj_subtree_com: array("nworld", "nbody", wp.vec3) = None
    adj_xipos: array("nworld", "nbody", wp.vec3) = None
    adj_xiquat: array("nworld", "nbody", wp.quat) = None
    ceff: array("nworld", "nbody", wp.vec3) = None
    kinematic_res_dof: array("nworld", "nv", float) = None
    res_geom_xpos: array("nworld", "ngeom", wp.vec3) = None
    res_geom_xquat: array("nworld", "ngeom", wp.quat) = None
    smooth_children: array("nworld", "nbody", wp.spatial_vector) = None
    adj_contact_pos: array("naconmax", wp.vec3) = None
    adj_contact_frame: array("naconmax", wp.mat33) = None
    adj_efc_pos: array("nworld", "njmax", float) = None

    # Optional body cotangents are local to a world, even for shared parameters.
    adj_cinert: array("nworld", "nbody", vec10) = None
    adj_cfrc_body: array("nworld", "nbody", wp.spatial_vector) = None

    ten_length: array("nworld", "ntendon", float) = None
    ten_J: array("nworld", "nJten", float) = None
    ten_wrapnum: array("nworld", "ntendon", int) = None
    ten_wrapadr: array("nworld", "ntendon", int) = None
    wrap_obj: array("nworld", "nwrap", wp.vec2i) = None
    wrap_xpos: array("nworld", "nwrap", wp.spatial_vector) = None
    flexnode_xpos: array("nworld", "nflexnode", wp.vec3) = None
    flexvert_xpos: array("nworld", "nflexvert", wp.vec3) = None
    flexedge_J: array("nworld", "nJfe", float) = None
    flexedge_length: array("nworld", "nflexedge", float) = None
    flexedge_velocity: array("nworld", "nflexedge", float) = None
    face_xpos: array("nworld", "nflexface", 9, wp.vec3) = None
    face_quat: array("nworld", "nflexface", wp.quat) = None
    flex_hessian_valid: array("nworld", "nflex", bool) = None
    res_ten_length: array("nworld", "ntendon", float) = None
    res_ten_J: array("nworld", "nJten", float) = None
    res_flexvert_xpos: array("nworld", "nflexvert", wp.vec3) = None
    collision_ctx: CollisionBackwardContext | None = None

    layout: tuple = ()
    model_info: ModelInfo | None = None


@dataclasses.dataclass
class SavedIntegration:
    """Values retained from the forward integrator.

    The velocity update is qvel_next = qvel + dt * qacc_step. For an explicit update,
    qacc_step is the solver's qacc and Q is None. Otherwise the integrator solves
    Q @ qacc_step = efc.Ma, where efc.Ma = M @ qacc. Q = M - dt * D, where D is the
    velocity derivative of the forces treated implicitly.

    For standalone free bodies, implicitfast resets their rows of Q to M and adds gyroscopic
    terms to each free_block for a separate 6x6 solve. Compact tiled steps with only scalar
    transmissions keep the exact diagonal of Q and read its off-diagonals from M.

    Attributes:
      qacc_step: acceleration passed to advance                   (nworld, nv)
      Q: unfactored integration matrix or just its diagonal      (nworld, nC or nv)
      free_block: free-body blocks before gyroscopic correction   (nworld, nbodyfree, 6, 6)
    """

    qacc_step: array("nworld", "nv", float)
    Q: array("nworld", "nC", float) = None
    free_block: array("nworld", "nbodyfree", mat66) = None


# eq=False lets replay distinguish step calls that share the same arrays.
@dataclasses.dataclass(eq=False)
class SavedStep:
    """Data retained for the backward pass of one step.

    d_in and d_out reference the caller's arrays. d_bwd combines them without copying.

    Attributes:
      m: model and parameter bindings at the start of the step
      d_in: input Data
      d_out: output Data
      d_bwd: Data read by backward, with inputs from d_in and results from d_out
      context: backward workspace shared by compatible steps
      integration: arrays used by the velocity update
      inactive: model parameters with gradients disabled when the step was recorded
      in_buffers: input array bindings and byte ranges used to match a replayed step
      out_buffers: output array bindings and byte ranges used to match a step or integrator
      poses_used: whether to propagate gradients from the step's pose outputs
      replay_poses: whether a later kinematics call overwrote the step's poses
      shared_fields: intermediate arrays shared with other steps and rebuilt on demand
    """

    m: Model
    d_in: Data
    d_out: Data
    d_bwd: Data = dataclasses.field(init=False)

    context: BackwardContext
    integration: SavedIntegration
    inactive: tuple[wp.array, ...]
    in_buffers: tuple[tuple[int, int, str, wp.array], ...] = dataclasses.field(init=False)
    out_buffers: tuple[tuple[int, int, str, wp.array], ...] = dataclasses.field(init=False)

    poses_used: bool = True
    replay_poses: bool = False
    shared_fields: frozenset[str] = frozenset()

    @property
    def compact(self) -> bool:
        """A compact step shares Jacobian scratch but retains its constraint rows.

        If a later recording also reuses the rows, the step needs dynamics
        replay. Keep the full set of overwritten fields for that case.
        """
        shared = self.shared_fields
        return shared.issuperset(BackwardFields.STEP_JACOBIAN) and shared.isdisjoint(BackwardFields.CONSTRAINT_SAVED)


@dataclasses.dataclass
class SavedFwdKinematics:
    """Data retained for the backward pass of fwd_kinematics.

    Attributes:
      m: model and parameter bindings at the time of the call
      d_out: Data that receives the pose outputs and their gradients
      context: shared scratch for tendon and flex derivatives
      d_bwd: Data with the configuration and poses used by the kinematics adjoint
      previous_step: step whose pose outputs this call overwrites, if any
      adjacent: whether the step immediately precedes this call on the tape
    """

    m: Model
    d_out: Data
    context: BackwardContext
    d_bwd: Data | None = None
    previous_step: SavedStep | None = None
    adjacent: bool = False
