# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example Robot Actuator Networks

Runs the actuator networks of a robot as tasks of a Warp task group, so that
a CUDA graph capture of the frame holds them as concurrent branches instead
of a chain.

Each world holds a fixed torso with two arms and two legs of two revolute
joints each. A joint-space PD law holds a pose; small recurrent networks,
randomly initialized here in place of trained actuator models, add an effort
to it. The networks are evaluated by Warp-NN's ONNX runtime, once per frame.

``--structure limbs`` gives every limb its own network. The networks only
read the joint state, so the frame is a fork and a join: step the physics,
evaluate the four networks side by side, apply their efforts.

``--structure coordination`` has dependencies that a fork and a join cannot
express exactly. An arm network and a slower leg network read the joint
state. A filter network smooths the arm efforts and needs only them. A
balance network corrects the leg efforts from the arm and leg efforts and
needs both. Each task takes the tokens of what it uses::

    arm network        state.read(), arm.write()
    leg network        state.read(), leg.write()
    arm effort filter  state.read(), arm.read(), filtered.write()
    balance network    arm.read(), leg.read(), balance.write()

so the filter starts as soon as the arm network is done, while the leg
network is still running. ``--tasks fork-join`` records the closest fork and
join form for comparison: both actuator networks, a join, then the filter
and the balance network; there the filter also waits for the leg network.

``--tasks none`` captures the frame as a chain. Task groups are proposed for
Warp and not released: with a Warp that has none, a warning says so and the
frame is captured as a chain. The three forms compute the same efforts.

Success criteria:
- Replicated torsos appear, each with two arms and two legs.
- The limbs move from hanging straight down to a stride pose and hold it
  while the networks add a small bounded effort.
- The simulation runs without warnings on a Warp that has task groups.

Runs:
- `python -m newton.examples robot_actuator_networks`
  - One network per limb, evaluated side by side.
- `python -m newton.examples robot_actuator_networks --structure coordination`
  - The arm effort filter does not wait for the leg network.
- `python -m newton.examples robot_actuator_networks --structure coordination --tasks fork-join`
  - The same motion, with the filter and the balance network after a join.
- `python -m newton.examples robot_actuator_networks --structure coordination --tasks none`
  - The same motion, with the frame captured as a chain.
"""

from __future__ import annotations

import logging
import os
import tempfile

import numpy as np
import warp as wp

import newton
import newton.examples

logger = logging.getLogger(__name__)

JOINTS_PER_LIMB = 2
LIMBS = ("left_arm", "right_arm", "left_leg", "right_leg")
EFFORT_SCALE = 0.5  # [N*m] for a network output of 1


def _export_network(path: str, hidden_size: int, seed: int) -> None:
    """Write a randomly initialized LSTM(2 -> hidden_size) + Linear(hidden_size -> 1) network as ONNX.

    The network maps two features per actuator to one effort, over a batch of
    actuators, and carries a hidden and a cell state from one call to the next.
    """
    try:
        import onnx  # noqa: PLC0415
        from onnx import TensorProto, helper, numpy_helper  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "This example requires the optional `onnx` package. Install it with `pip install newton[onnx]`."
        ) from exc

    rng = np.random.default_rng(seed)
    w = (rng.standard_normal((1, 4 * hidden_size, 2)) * 0.3).astype(np.float32)
    r = (rng.standard_normal((1, 4 * hidden_size, hidden_size)) * 0.3 / np.sqrt(hidden_size / 8.0)).astype(np.float32)
    b = (rng.standard_normal((1, 8 * hidden_size)) * 0.05).astype(np.float32)
    w_out = (rng.standard_normal((1, hidden_size)) * 0.3 / np.sqrt(hidden_size / 8.0)).astype(np.float32)
    b_out = np.zeros((1,), dtype=np.float32)

    def value_info(name, shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    lstm = helper.make_node(
        "LSTM", ["input", "W", "R", "B", "", "h_in", "c_in"], ["Y", "h_out", "c_out"], hidden_size=hidden_size
    )
    squeeze = helper.make_node("Squeeze", ["Y", "squeeze_axes"], ["Y_2d"])
    linear = helper.make_node("Gemm", ["Y_2d", "W_out", "b_out"], ["output"], alpha=1.0, beta=1.0, transB=1)
    graph = helper.make_graph(
        [lstm, squeeze, linear],
        "actuator_network",
        [
            value_info("input", [1, None, 2]),
            value_info("h_in", [1, None, hidden_size]),
            value_info("c_in", [1, None, hidden_size]),
        ],
        [
            value_info("output", [None, 1]),
            value_info("h_out", [1, None, hidden_size]),
            value_info("c_out", [1, None, hidden_size]),
        ],
        initializer=[
            numpy_helper.from_array(w, name="W"),
            numpy_helper.from_array(r, name="R"),
            numpy_helper.from_array(b, name="B"),
            numpy_helper.from_array(w_out, name="W_out"),
            numpy_helper.from_array(b_out, name="b_out"),
            numpy_helper.from_array(np.array([0, 1], dtype=np.int64), name="squeeze_axes"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, path)


@wp.kernel(enable_backward=False)
def _assemble_joint_inputs(
    dofs: wp.array[int],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_target: wp.array[float],
    features: wp.array3d[float],
):
    i = wp.tid()
    dof = dofs[i]
    features[0, i, 0] = joint_target[dof] - joint_q[dof]
    features[0, i, 1] = joint_qd[dof]


@wp.kernel(enable_backward=False)
def _assemble_filter_inputs(
    dofs: wp.array[int],
    effort: wp.array2d[float],
    joint_qd: wp.array[float],
    features: wp.array3d[float],
):
    i = wp.tid()
    features[0, i, 0] = effort[i, 0]
    features[0, i, 1] = joint_qd[dofs[i]]


@wp.kernel(enable_backward=False)
def _assemble_balance_inputs(
    leg_effort: wp.array2d[float],
    arm_effort: wp.array2d[float],
    features: wp.array3d[float],
):
    i = wp.tid()
    features[0, i, 0] = leg_effort[i, 0]
    features[0, i, 1] = arm_effort[i, 0]


@wp.kernel(enable_backward=False)
def _apply_efforts(
    dofs: wp.array[int],
    effort: wp.array2d[float],
    correction: wp.array2d[float],
    scale: float,
    joint_f: wp.array[float],
):
    i = wp.tid()
    joint_f[dofs[i]] = scale * wp.clamp(effort[i, 0] + correction[i, 0], -1.0, 1.0)


class ActuatorNetwork:
    """A recurrent network over a batch of actuators, with its input and its state.

    Args:
        directory: Where to write the ONNX file of the network.
        name: Name of the network.
        dofs: Indices of the joint DOFs the network is evaluated for.
        hidden_size: Width of the recurrent state. The cost of the network grows with it.
        seed: Seed of the weights.
        device: Device the network runs on.
    """

    def __init__(self, directory: str, name: str, dofs: np.ndarray, hidden_size: int, seed: int, device):
        from warp_nn.runtime import OnnxRuntime  # noqa: PLC0415

        path = os.path.join(directory, f"{name}.onnx")
        _export_network(path, hidden_size, seed)
        self.name = name
        self.count = len(dofs)
        self.dofs = wp.array(dofs, dtype=int, device=device)
        self.runtime = OnnxRuntime(path, device=device)
        self.features = wp.zeros((1, self.count, 2), dtype=float, device=device)
        self.hidden = wp.zeros((1, self.count, hidden_size), dtype=float, device=device)
        self.cell = wp.zeros((1, self.count, hidden_size), dtype=float, device=device)
        # The first call allocates the buffers of the runtime, which must precede a graph capture.
        # Later calls write to the same buffers, so the output can be read by other networks.
        self.effort = self.evaluate()
        self.hidden.zero_()
        self.cell.zero_()

    def evaluate(self) -> wp.array2d[float]:
        """Evaluate the network on its input, advance its state, and return its output, shape ``(count, 1)``."""
        out = self.runtime({"input": self.features, "h_in": self.hidden, "c_in": self.cell})
        wp.copy(self.hidden, out["h_out"])
        wp.copy(self.cell, out["c_out"])
        return out["output"]


class Example:
    def __init__(self, viewer, args):
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = 2
        self.sim_dt = self.frame_dt / self.sim_substeps

        self.world_count = args.world_count
        self.structure = args.structure
        self.tasks = args.tasks
        self.viewer = viewer

        # A fixed torso with four limbs of two links, hanging straight down.
        robot = newton.ModelBuilder()
        robot.default_shape_cfg.density = 200.0
        robot.add_shape_box(-1, xform=wp.transform(wp.vec3(0.0, 0.0, 1.2), wp.quat_identity()), hx=0.1, hy=0.2, hz=0.3)
        half_length = 0.15
        radius = 0.04
        anchors = {
            "left_arm": wp.vec3(0.0, 0.26, 1.45),
            "right_arm": wp.vec3(0.0, -0.26, 1.45),
            "left_leg": wp.vec3(0.0, 0.1, 0.88),
            "right_leg": wp.vec3(0.0, -0.1, 0.88),
        }
        # Stride pose [rad]: opposite arm and leg forward.
        pose = {
            "left_arm": (0.7, 0.5),
            "right_arm": (-0.5, 0.3),
            "left_leg": (-0.4, -0.5),
            "right_leg": (0.5, -0.3),
        }
        for limb in LIMBS:
            parent = -1
            parent_xform = wp.transform(anchors[limb], wp.quat_identity())
            joints = []
            for target in pose[limb]:
                link = robot.add_link()
                robot.add_shape_capsule(link, radius=radius, half_height=half_length)
                joints.append(
                    robot.add_joint_revolute(
                        parent=parent,
                        child=link,
                        axis=wp.vec3(0.0, 1.0, 0.0),
                        parent_xform=parent_xform,
                        child_xform=wp.transform(wp.vec3(0.0, 0.0, half_length), wp.quat_identity()),
                        target_q=target,
                        target_ke=30.0,
                        target_kd=3.0,
                        armature=0.05,
                        actuator_mode=newton.JointTargetMode.POSITION,
                    )
                )
                parent = link
                parent_xform = wp.transform(wp.vec3(0.0, 0.0, -half_length), wp.quat_identity())
            robot.add_articulation(joints, label=limb)
        for shape in range(robot.shape_count):
            robot.shape_flags[shape] &= ~newton.ShapeFlags.COLLIDE_SHAPES

        builder = newton.ModelBuilder()
        builder.replicate(robot, self.world_count, spacing=(1.2, 1.2, 0.0))
        self.model = builder.finalize()
        self.device = self.model.device
        self.solver = newton.solvers.SolverFeatherstone(self.model)

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.contacts = None
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)

        # Joint DOFs are ordered by world, then by limb, then along the limb.
        dofs_per_world = len(LIMBS) * JOINTS_PER_LIMB
        dofs = np.arange(self.world_count * dofs_per_world).reshape(self.world_count, len(LIMBS), JOINTS_PER_LIMB)
        arm_dofs = dofs[:, :2].reshape(-1)
        leg_dofs = dofs[:, 2:].reshape(-1)
        self.joint_target = self.control.joint_target_q

        with tempfile.TemporaryDirectory(prefix="newton-actuator-networks-") as directory:

            def network(name, network_dofs, seed):
                # Widths are given for the arm, leg, filter and balance networks; a limb network has its limb's.
                size = {"arm": 0, "leg": 1, "arm_filter": 2, "balance": 3}.get(name, 0 if "arm" in name else 1)
                return ActuatorNetwork(directory, name, network_dofs, args.hidden_sizes[size], seed, self.device)

            if self.structure == "limbs":
                self.limb_networks = [network(limb, dofs[:, i].reshape(-1), seed=i) for i, limb in enumerate(LIMBS)]
            else:
                self.arm_network = network("arm", arm_dofs, seed=0)
                self.leg_network = network("leg", leg_dofs, seed=1)
                self.filter_network = network("arm_filter", arm_dofs, seed=2)
                self.balance_network = network("balance", leg_dofs, seed=3)
        self.no_correction = wp.zeros((len(arm_dofs), 1), dtype=float, device=self.device)

        self.use_tasks = self.tasks != "none"
        if self.use_tasks and not hasattr(wp, "ScopedTaskGroup"):
            logger.warning(
                "--tasks %s is unavailable: Warp %s has no task groups. Capturing the frame as a chain.",
                self.tasks,
                wp.__version__,
            )
            self.use_tasks = False
        if self.use_tasks:
            # What the tasks of a frame take turns on. The tokens hold no data.
            self.state_token = wp.TaskToken()  # the joint state
            self.control_token = wp.TaskToken()  # the joint efforts given to the solver
            self.limb_tokens = [wp.TaskToken() for _ in LIMBS]  # the output of each limb network
            self.arm_token = wp.TaskToken()  # the output of the arm network
            self.leg_token = wp.TaskToken()  # the output of the leg network
            self.filtered_token = wp.TaskToken()  # the output of the arm effort filter
            self.balance_token = wp.TaskToken()  # the output of the balance network

        self.viewer.set_model(self.model)
        self.viewer.set_camera(pos=wp.vec3(-3.5, -3.5, 2.5), pitch=-15.0, yaw=45.0)

        self.capture()

    def capture(self):
        self.graph = None
        if not self.device.is_cuda:
            return
        with wp.ScopedDevice(self.device):
            with wp.ScopedCapture() as capture:
                self.simulate()
        self.graph = capture.graph

    # The sections of a frame.

    def integrate(self):
        """Step the physics with the efforts of the previous frame."""
        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def evaluate_actuator_network(self, network: ActuatorNetwork):
        """Evaluate a network that maps the position error and the velocity of its joints to an effort."""
        wp.launch(
            _assemble_joint_inputs,
            dim=network.count,
            inputs=[network.dofs, self.state_0.joint_q, self.state_0.joint_qd, self.joint_target],
            outputs=[network.features],
            device=self.device,
        )
        network.evaluate()

    def evaluate_filter_network(self):
        """Smooth the arm efforts; reads the output of the arm network."""
        network = self.filter_network
        wp.launch(
            _assemble_filter_inputs,
            dim=network.count,
            inputs=[network.dofs, self.arm_network.effort, self.state_0.joint_qd],
            outputs=[network.features],
            device=self.device,
        )
        network.evaluate()

    def evaluate_balance_network(self):
        """Correct the leg efforts; reads the outputs of the arm network and of the leg network."""
        network = self.balance_network
        wp.launch(
            _assemble_balance_inputs,
            dim=network.count,
            inputs=[self.leg_network.effort, self.arm_network.effort],
            outputs=[network.features],
            device=self.device,
        )
        network.evaluate()

    def apply_efforts(self, network: ActuatorNetwork, correction: wp.array2d[float] | None = None):
        wp.launch(
            _apply_efforts,
            dim=network.count,
            inputs=[
                network.dofs,
                network.effort,
                self.no_correction if correction is None else correction,
                EFFORT_SCALE,
            ],
            outputs=[self.control.joint_f],
            device=self.device,
        )

    def apply_limb_efforts(self):
        for network in self.limb_networks:
            self.apply_efforts(network)

    def apply_coordinated_efforts(self):
        self.apply_efforts(self.filter_network)
        self.apply_efforts(self.leg_network, self.balance_network.effort)

    # One frame, in each structure and each form.

    def simulate(self):
        if self.structure == "limbs":
            if self.use_tasks:
                self.simulate_limbs_tasks()
            else:
                self.simulate_limbs_chain()
        elif not self.use_tasks:
            self.simulate_coordination_chain()
        elif self.tasks == "fork-join":
            self.simulate_coordination_fork_join()
        else:
            self.simulate_coordination_tokens()

    def simulate_limbs_chain(self):
        self.integrate()
        for network in self.limb_networks:
            self.evaluate_actuator_network(network)
        self.apply_limb_efforts()

    def simulate_limbs_tasks(self):
        # A fork and a join: with tokens or with a group of independent tasks, the graph is the same.
        state, control = self.state_token, self.control_token
        with wp.ScopedTaskGroup():
            with wp.ScopedTask(state.write(), control.read()):
                self.integrate()
            for network, limb in zip(self.limb_networks, self.limb_tokens, strict=True):
                with wp.ScopedTask(state.read(), limb.write()):
                    self.evaluate_actuator_network(network)
            with wp.ScopedTask(*(limb.read() for limb in self.limb_tokens), control.write()):
                self.apply_limb_efforts()

    def simulate_coordination_chain(self):
        self.integrate()
        self.evaluate_actuator_network(self.arm_network)
        self.evaluate_actuator_network(self.leg_network)
        self.evaluate_filter_network()
        self.evaluate_balance_network()
        self.apply_coordinated_efforts()

    def simulate_coordination_fork_join(self):
        # The closest fork and join form: work recorded after a group follows all of its tasks.
        self.integrate()
        with wp.ScopedTaskGroup():
            with wp.ScopedTask():
                self.evaluate_actuator_network(self.arm_network)
            with wp.ScopedTask():
                self.evaluate_actuator_network(self.leg_network)
        with wp.ScopedTaskGroup():
            with wp.ScopedTask():  # also waits for the leg network
                self.evaluate_filter_network()
            with wp.ScopedTask():
                self.evaluate_balance_network()
        self.apply_coordinated_efforts()

    def simulate_coordination_tokens(self):
        state, control = self.state_token, self.control_token
        arm, leg, filtered, balance = self.arm_token, self.leg_token, self.filtered_token, self.balance_token
        with wp.ScopedTaskGroup():
            with wp.ScopedTask(state.write(), control.read()):
                self.integrate()
            with wp.ScopedTask(state.read(), arm.write()):
                self.evaluate_actuator_network(self.arm_network)
            with wp.ScopedTask(state.read(), leg.write()):
                self.evaluate_actuator_network(self.leg_network)
            with wp.ScopedTask(state.read(), arm.read(), filtered.write()):  # does not wait for the leg network
                self.evaluate_filter_network()
            with wp.ScopedTask(arm.read(), leg.read(), balance.write()):
                self.evaluate_balance_network()
            with wp.ScopedTask(filtered.read(), leg.read(), balance.read(), control.write()):
                self.apply_coordinated_efforts()

    def step(self):
        if self.graph:
            with wp.ScopedDevice(self.device):
                wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()

    def test_final(self):
        joint_q = self.state_0.joint_q.numpy()
        joint_qd = self.state_0.joint_qd.numpy()
        joint_f = self.control.joint_f.numpy()
        assert np.all(np.isfinite(joint_q)) and np.all(np.isfinite(joint_qd)), "the joint state is not finite"
        # The PD law holds the pose against gravity and the bounded efforts of the networks.
        error = np.abs(joint_q - self.joint_target.numpy())
        assert error.max() < 0.3, f"joints are {error.max():.3f} rad away from the pose"
        assert np.abs(joint_qd).max() < 1.0, f"joints still move at {np.abs(joint_qd).max():.3f} rad/s"
        # The networks contribute, within their bound.
        assert np.abs(joint_f).max() > 1.0e-3, "the networks apply no effort"
        assert np.abs(joint_f).max() <= EFFORT_SCALE + 1.0e-6, "the efforts of the networks exceed their bound"

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.set_defaults(world_count=16)
        parser.add_argument(
            "--structure",
            type=str,
            default="limbs",
            choices=["limbs", "coordination"],
            help="Networks of the frame: one per limb, or arm and leg networks with a filter and a balance network.",
        )
        parser.add_argument(
            "--tasks",
            type=str,
            default="tokens",
            choices=["tokens", "fork-join", "none"],
            help="How the frame is recorded: tasks ordered by tokens, forks and joins, or a chain.",
        )
        parser.add_argument(
            "--hidden-sizes",
            type=int,
            nargs=4,
            default=[8, 64, 64, 8],
            metavar=("ARM", "LEG", "FILTER", "BALANCE"),
            help="Width of the arm, leg, arm effort filter and balance networks. A wider network is slower: "
            "by default the leg network and the filter are.",
        )
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)

    example = Example(viewer, args)

    newton.examples.run(example, args)
