# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Smoke tests for the coupled solver prototype."""

import unittest
from typing import ClassVar
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton._src.geometry.flags import ParticleFlags, ShapeFlags
from newton._src.solvers.coupled.interface import CouplingEndpointKind, CouplingInterface
from newton._src.solvers.coupled.solver_coupled import _filter_soft_contacts_global_shape_ids_kernel
from newton._src.solvers.mujoco.equality import _add_equality_constraint
from newton._src.solvers.mujoco.kernels import eval_mujoco_coupling_gravity_acceleration_kernel
from newton.solvers import (
    SolverBase,
    SolverFeatherstone,
    SolverImplicitMPM,
    SolverMuJoCo,
    SolverSemiImplicit,
    SolverVBD,
    SolverXPBD,
)
from newton.solvers.experimental.coupled import (
    ModelView,
    SolverCoupled,
    SolverCoupledProxy,
)
from newton.tests._deformable_test_utils import _add_curve, _add_surface, _add_test_anchored_cable, _add_volume
from newton.tests.unittest_utils import (
    MUJOCO_MODULES,
    add_function_test,
    get_cuda_test_devices,
    get_test_devices,
    requires,
)


@wp.kernel(enable_backward=False)
def _write_proxy_body_wrench_kernel(
    body_local_to_proxy_global: wp.array[int],
    out_body_f: wp.array[wp.spatial_vector],
):
    local_body = wp.tid()
    global_body = body_local_to_proxy_global[local_body]
    if global_body >= 0:
        out_body_f[global_body] = wp.spatial_vector(wp.vec3(1.0, 2.0, 3.0), wp.vec3(4.0, 5.0, 6.0))


@wp.kernel(enable_backward=False)
def _kick_proxy_particle_kernel(particle_qd: wp.array[wp.vec3]):
    particle_qd[0] = particle_qd[0] + wp.vec3(0.0, 2.0, 0.0)


@wp.kernel(enable_backward=False)
def _write_proxy_particle_force_kernel(
    particle_local_to_proxy_global: wp.array[int],
    out_particle_f: wp.array[wp.vec3],
):
    local_particle = wp.tid()
    global_particle = particle_local_to_proxy_global[local_particle]
    if global_particle >= 0:
        out_particle_f[global_particle] = wp.vec3(0.0, 7.0, 0.0)


class _BodyForceRecordingSolver(SolverBase, CouplingInterface):
    """Test solver that records body forces and otherwise copies state."""

    instances: ClassVar[list] = []

    def __init__(self, model):
        super().__init__(model)
        self.input_body_f = []
        self.instances.append(self)

    def step(self, state_in, state_out, control, contacts, dt):
        del control, contacts, dt
        self.input_body_f.append(state_in.body_f.numpy().copy())
        wp.copy(state_out.body_q, state_in.body_q)
        wp.copy(state_out.body_qd, state_in.body_qd)


class _ParticleForceRecordingSolver(SolverBase, CouplingInterface):
    """Test solver that records particle forces and otherwise copies state."""

    instances: ClassVar[list] = []

    def __init__(self, model):
        super().__init__(model)
        self.input_particle_f = []
        self.instances.append(self)

    def step(self, state_in, state_out, control, contacts, dt):
        del control, contacts, dt
        self.input_particle_f.append(state_in.particle_f.numpy().copy())
        wp.copy(state_out.particle_q, state_in.particle_q)
        wp.copy(state_out.particle_qd, state_in.particle_qd)


class _ControlRecordingSolver(SolverBase, CouplingInterface):
    """Test solver that records entry-local control arrays."""

    instances: ClassVar[list] = []

    def __init__(self, model):
        super().__init__(model)
        self.joint_f = []
        self.joint_target_q = []
        self.joint_target_qd = []
        self.custom_gain = []
        self.instances.append(self)

    def step(self, state_in, state_out, control, contacts, dt):
        del contacts, dt
        self.joint_f.append(None if control is None or control.joint_f is None else control.joint_f.numpy().copy())
        self.joint_target_q.append(
            None if control is None or control.joint_target_q is None else control.joint_target_q.numpy().copy()
        )
        self.joint_target_qd.append(
            None if control is None or control.joint_target_qd is None else control.joint_target_qd.numpy().copy()
        )
        gain = None if control is None else getattr(control, "gain", None)
        self.custom_gain.append(None if gain is None else gain.numpy().copy())
        if state_in.body_q is not None and state_out.body_q is not None:
            wp.copy(state_out.body_q, state_in.body_q)
            wp.copy(state_out.body_qd, state_in.body_qd)
        if state_in.joint_q is not None and state_out.joint_q is not None:
            wp.copy(state_out.joint_q, state_in.joint_q)
            wp.copy(state_out.joint_qd, state_in.joint_qd)


class _FullSurfaceControlRecordingSolver(_ControlRecordingSolver):
    """Test solver that accepts full-surface soft contacts."""

    def coupling_supports_full_surface_soft_contacts(self) -> bool:
        return True


class _InPlaceRecordingParticleSolver(SolverBase, CouplingInterface):
    """Test solver that records whether it was stepped in-place."""

    instances: ClassVar[dict[str, "_InPlaceRecordingParticleSolver"]] = {}

    def __init__(self, model):
        super().__init__(model)
        self.in_place_calls = []
        self.dt_values = []
        self.instances[model.name] = self

    def step(self, state_in, state_out, control, contacts, dt):
        del control, contacts
        self.in_place_calls.append(state_in is state_out)
        self.dt_values.append(dt)
        if state_in is not state_out:
            wp.copy(state_out.particle_q, state_in.particle_q)
            wp.copy(state_out.particle_qd, state_in.particle_qd)
        wp.launch(_kick_proxy_particle_kernel, dim=1, inputs=[state_out.particle_qd], device=self.model.device)


class _ProxyParticleKickSolver(SolverBase, CouplingInterface):
    """Destination test solver that applies a fixed impulse to proxy particle 0."""

    def step(self, state_in, state_out, control, contacts, dt):
        del control, contacts, dt
        wp.copy(state_out.particle_q, state_in.particle_q)
        wp.copy(state_out.particle_qd, state_in.particle_qd)
        wp.launch(_kick_proxy_particle_kernel, dim=1, inputs=[state_out.particle_qd], device=self.model.device)


class _ProxyParticleHookSolver(SolverBase, CouplingInterface):
    """Destination test solver that exposes particle proxy rewind/harvest hooks."""

    instances: ClassVar[list] = []

    def __init__(self, model):
        super().__init__(model)
        self.rewind_calls = 0
        self.harvest_calls = 0
        self.instances.append(self)

    def coupling_rewind_proxy_particle(
        self,
        particle_local_to_proxy_global,
        state,
        coupling_forces,
        particle_gravity_acceleration,
        dt,
    ):
        del particle_local_to_proxy_global, state, coupling_forces, particle_gravity_acceleration, dt
        self.rewind_calls += 1

    def coupling_harvest_proxy_particle_forces(
        self,
        particle_local_to_proxy_global,
        out_particle_f,
        *,
        particle_qd_before,
        state,
        state_out,
        contacts,
        dt,
    ):
        del particle_qd_before, state, state_out, contacts, dt
        self.harvest_calls += 1
        wp.launch(
            _write_proxy_particle_force_kernel,
            dim=particle_local_to_proxy_global.shape[0],
            inputs=[particle_local_to_proxy_global, out_particle_f],
            device=self.model.device,
        )

    def step(self, state_in, state_out, control, contacts, dt):
        del control, contacts, dt
        wp.copy(state_out.particle_q, state_in.particle_q)
        wp.copy(state_out.particle_qd, state_in.particle_qd)


class _ZeroingProxyParticleHookSolver(_ProxyParticleHookSolver):
    """Destination test solver that clears proxy particle feedback before writing."""

    def coupling_harvest_proxy_particle_forces(
        self,
        particle_local_to_proxy_global,
        out_particle_f,
        *,
        particle_qd_before,
        state,
        state_out,
        contacts,
        dt,
    ):
        out_particle_f.zero_()
        super().coupling_harvest_proxy_particle_forces(
            particle_local_to_proxy_global,
            out_particle_f,
            particle_qd_before=particle_qd_before,
            state=state,
            state_out=state_out,
            contacts=contacts,
            dt=dt,
        )


class _ProxyBodyHookSolver(SolverBase, CouplingInterface):
    """Destination test solver that writes proxy-indexed body feedback."""

    instances: ClassVar[list] = []

    def __init__(self, model):
        super().__init__(model)
        self.harvest_calls = 0
        self.instances.append(self)

    def coupling_harvest_proxy_wrenches(
        self,
        body_local_to_proxy_global,
        out_body_f,
        *,
        body_qd_before,
        state,
        state_out,
        contacts,
        dt,
    ):
        del body_qd_before, state, state_out, contacts, dt
        self.harvest_calls += 1
        wp.launch(
            _write_proxy_body_wrench_kernel,
            dim=body_local_to_proxy_global.shape[0],
            inputs=[body_local_to_proxy_global, out_body_f],
            device=self.model.device,
        )

    def step(self, state_in, state_out, control, contacts, dt):
        del control, contacts, dt
        wp.copy(state_out.body_q, state_in.body_q)
        wp.copy(state_out.body_qd, state_in.body_qd)


class _AffineBodyForceSourceSolver(SolverBase, CouplingInterface):
    """Map the input body-force x component to output linear velocity."""

    def step(self, state_in, state_out, control, contacts, dt):
        del control, contacts, dt
        wp.copy(state_out.body_q, state_in.body_q)
        body_qd = state_in.body_qd.numpy().copy()
        body_qd[:, 0] = state_in.body_f.numpy()[:, 0]
        state_out.body_qd.assign(body_qd)


class _AffineProxyBodyFeedbackSolver(SolverBase, CouplingInterface):
    """Return the scalar affine feedback map H(x) = -2x + 1."""

    def coupling_rewind_proxy_body(
        self,
        body_local_to_proxy_global,
        state,
        coupling_forces,
        body_gravity_acceleration,
        dt,
    ):
        del body_local_to_proxy_global, state, coupling_forces, body_gravity_acceleration, dt

    def coupling_harvest_proxy_wrenches(
        self,
        body_local_to_proxy_global,
        out_body_f,
        *,
        body_qd_before,
        state,
        state_out,
        contacts,
        dt,
    ):
        del state, state_out, contacts, dt
        proxy_ids = body_local_to_proxy_global.numpy()
        velocity = body_qd_before.numpy()
        force = np.zeros_like(out_body_f.numpy())
        for local_body, proxy_id in enumerate(proxy_ids):
            if proxy_id >= 0:
                force[proxy_id, 0] = -2.0 * velocity[local_body, 0] + 1.0
        out_body_f.assign(force)

    def step(self, state_in, state_out, control, contacts, dt):
        del control, contacts, dt
        wp.copy(state_out.body_q, state_in.body_q)
        wp.copy(state_out.body_qd, state_in.body_qd)


class _StepCountingCopySolver(SolverBase, CouplingInterface):
    """Test solver that records how many times it is stepped."""

    instances: ClassVar[dict[str, "_StepCountingCopySolver"]] = {}

    def __init__(self, model):
        super().__init__(model)
        self.step_count = 0
        self.dt_values = []
        self.model_notify_flags = []
        self.instances[model.name] = self

    def notify_model_changed(self, flags: int) -> None:
        self.model_notify_flags.append(int(flags))

    def step(self, state_in, state_out, control, contacts, dt):
        del control, contacts
        self.step_count += 1
        self.dt_values.append(dt)
        if state_in.body_q is not None and state_out.body_q is not None:
            wp.copy(state_out.body_q, state_in.body_q)
            wp.copy(state_out.body_qd, state_in.body_qd)
        if state_in.particle_q is not None and state_out.particle_q is not None:
            wp.copy(state_out.particle_q, state_in.particle_q)
            wp.copy(state_out.particle_qd, state_in.particle_qd)


class _ProxyHeightRecordingSolver(SolverBase, CouplingInterface):
    """Test destination that records the proxy body height each step sees and writes no proxy rows."""

    instances: ClassVar[dict[str, "_ProxyHeightRecordingSolver"]] = {}

    def __init__(self, model):
        super().__init__(model)
        self.proxy_row = int(np.flatnonzero(model.body_flags.numpy() & int(newton.BodyFlags.PROXY))[0])
        self.heights = []
        self.instances[model.name] = self

    def step(self, state_in, state_out, control, contacts, dt):
        del state_out, control, contacts, dt
        self.heights.append(float(state_in.body_q.numpy()[self.proxy_row][2]))


class _EffectiveMassCountingSolver(_StepCountingCopySolver):
    """Copy solver that counts effective-mass evaluations and keeps the default refresh flags."""

    def __init__(self, model):
        super().__init__(model)
        self.effective_mass_evals = 0

    def coupling_eval_effective_mass_block(self, *args, **kwargs):
        self.effective_mass_evals += 1
        super().coupling_eval_effective_mass_block(*args, **kwargs)


class _JointEffectiveMassCountingSolver(_EffectiveMassCountingSolver):
    def coupling_effective_mass_refresh_flags(self) -> int:
        return int(newton.ModelFlags.JOINT_PROPERTIES)


class _BodyObservableCopySolver(_StepCountingCopySolver):
    """Copy solver that fills body-indexed solver observables."""

    SUPPORTED_OBSERVABLES = frozenset(
        {
            newton.solvers.SolverBase.ObservableKind.BODY_QDD,
            newton.solvers.SolverBase.ObservableKind.BODY_PARENT_F,
        }
    )

    def step(self, state_in, state_out, control, contacts, dt, *, observables=None):
        self.validate_observables(observables, contacts)
        super().step(state_in, state_out, control, contacts, dt)
        if observables is None:
            return
        value = 1.0 if self.model.name == "left" else 2.0
        if observables.is_requested(newton.solvers.SolverBase.ObservableKind.BODY_QDD):
            observables.body_qdd.fill_(value)
        if observables.is_requested(newton.solvers.SolverBase.ObservableKind.BODY_PARENT_F):
            observables.body_parent_f.fill_(value + 10.0)


class _ResetRecordingCopySolver(_StepCountingCopySolver):
    """Copy solver that records validated reset calls."""

    instances: ClassVar[dict[str, "_ResetRecordingCopySolver"]] = {}

    def __init__(self, model):
        super().__init__(model)
        self.reset_calls = []

    def reset(self, state, world_mask=None, flags=None):
        super().reset(state, world_mask, flags)
        self.reset_calls.append((state, world_mask, flags))


class _ContactRecordingCopySolver(_StepCountingCopySolver):
    """Copy solver that records rigid contact shape ids seen by step()."""

    instances: ClassVar[dict[str, "_ContactRecordingCopySolver"]] = {}

    def __init__(self, model):
        super().__init__(model)
        self.rigid_shape0_steps = []
        self.rigid_shape1_steps = []
        self.step_contacts = []

    def step(self, state_in, state_out, control, contacts, dt):
        self.step_contacts.append(contacts)
        if contacts is not None and contacts.rigid_contact_count is not None:
            contact_count = int(contacts.rigid_contact_count.numpy()[0])
            self.rigid_shape0_steps.append(contacts.rigid_contact_shape0.numpy()[:contact_count].copy())
            self.rigid_shape1_steps.append(contacts.rigid_contact_shape1.numpy()[:contact_count].copy())
        super().step(state_in, state_out, control, contacts, dt)


class _ContactRecordingBodyHarvestSolver(_ContactRecordingCopySolver):
    """Contact-recording solver with custom body proxy contact hooks."""

    instances: ClassVar[dict[str, "_ContactRecordingBodyHarvestSolver"]] = {}

    def __init__(self, model):
        super().__init__(model)
        self.harvest_contacts = []

    def coupling_prepare_proxy_contacts(self, state, contacts, *, contacts_freshly_detected=False):
        del state, contacts_freshly_detected
        return contacts

    def coupling_harvest_proxy_wrenches(
        self,
        body_local_to_proxy_global,
        out_body_f,
        *,
        body_qd_before,
        state,
        state_out,
        contacts,
        dt,
    ):
        del body_local_to_proxy_global, out_body_f, body_qd_before, state, state_out, dt
        self.harvest_contacts.append(contacts)


class _FakeProxyCollisionPipeline:
    """Minimal collision pipeline used to test proxy-coupler scheduling."""

    def __init__(self, device, contacts=None):
        self.contacts_obj = contacts if contacts is not None else newton.Contacts(0, 0, device=device)
        self.contacts_calls = 0
        self.collide_calls = 0

    def contacts(self):
        self.contacts_calls += 1
        return self.contacts_obj

    def collide(self, state, contacts):
        del state
        self.collide_calls += 1
        self.last_contacts = contacts


class TestModelView(unittest.TestCase):
    """Test ModelView attribute delegation and overrides."""

    def setUp(self):
        builder = newton.ModelBuilder()
        builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.add_body(mass=2.0, inertia=wp.mat33(np.eye(3)))
        builder.add_shape_sphere(body=0, radius=0.1)
        builder.add_shape_sphere(body=1, radius=0.2)
        self.model = builder.finalize(device="cpu")

    def test_fallback_to_parent(self):
        """Unoverridden attributes should come from the parent model."""
        view = ModelView(self.model, "test")
        self.assertEqual(view.body_count, 2)
        self.assertIs(view.body_q, self.model.body_q)
        self.assertEqual(view.device, self.model.device)

    def test_override(self):
        """Overridden attributes should take precedence."""
        view = ModelView(self.model, "test")
        new_mass = wp.zeros(2, dtype=float, device="cpu")
        view.body_inv_mass = new_mass

        self.assertIs(view.body_inv_mass, new_mass)
        # Parent unchanged
        self.assertIsNot(self.model.body_inv_mass, new_mass)

    def test_count_override_slices_frequency_arrays(self):
        """Frequency-matched arrays should follow view-local counts."""
        view = ModelView(self.model, "test")
        view.body_count = 1
        view.shape_count = 1

        self.assertEqual(view.body_mass.shape[0], 1)
        self.assertEqual(view.body_inv_mass.shape[0], 1)
        self.assertEqual(view.shape_flags.shape[0], 1)
        self.assertEqual(self.model.body_mass.shape[0], 2)

    def test_control_uses_view_joint_arrays(self):
        """Create controls from the view's joint arrays."""
        view = ModelView(self.model, "test")
        view.joint_dof_count = 6
        view.joint_f = wp.full(6, 2.0, dtype=float, device="cpu")

        np.testing.assert_array_equal(view.control().joint_f.numpy(), np.full(6, 2.0))
        self.assertIs(view.control(clone_variables=False).joint_f, view.joint_f)
        self.assertEqual(self.model.control().joint_f.shape[0], 12)

    def test_zero_count_override_exposes_empty_frequency_arrays(self):
        """Zero-count views should expose empty arrays, not parent arrays."""
        builder = newton.ModelBuilder()
        builder.add_particle(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0)
        model = builder.finalize(device="cpu")
        view = ModelView(model, "test")
        view.particle_count = 0

        self.assertEqual(view.particle_mass.shape[0], 0)
        self.assertEqual(view.particle_inv_mass.shape[0], 0)
        self.assertEqual(model.particle_mass.shape[0], 1)

    def test_disable_body_dynamics(self):
        """disable_body_dynamics should zero inverse inertia without changing flags."""
        view = ModelView(self.model, "test")
        indices = wp.array([1], dtype=int, device="cpu")
        mass_before = self.model.body_mass.numpy().copy()
        inertia_before = self.model.body_inertia.numpy().copy()
        view.disable_body_dynamics(indices)

        mass = view.body_mass.numpy()
        inertia = view.body_inertia.numpy()
        inv_mass = view.body_inv_mass.numpy()
        inv_inertia = view.body_inv_inertia.numpy()
        flags = view.body_flags.numpy()
        parent_flags = self.model.body_flags.numpy()
        dynamic = int(newton.BodyFlags.DYNAMIC)
        kinematic = int(newton.BodyFlags.KINEMATIC)
        # Body 0 should be unchanged (non-zero)
        self.assertGreater(mass[0], 0.0)
        self.assertGreater(inv_mass[0], 0.0)
        self.assertNotEqual(flags[0] & dynamic, 0)
        self.assertEqual(flags[0] & kinematic, 0)
        # Body 1 should keep forward inertial metadata but become immovable.
        self.assertEqual(mass[1], mass_before[1])
        self.assertEqual(inv_mass[1], 0.0)
        np.testing.assert_allclose(inertia[1], inertia_before[1])
        np.testing.assert_allclose(inv_inertia[1], np.zeros((3, 3)))
        self.assertNotEqual(flags[1] & dynamic, 0)
        self.assertEqual(flags[1] & kinematic, 0)
        self.assertNotEqual(parent_flags[1] & dynamic, 0)
        self.assertEqual(parent_flags[1] & kinematic, 0)

    def test_disable_joints_rewrites_rod_type_in_view(self):
        """Preserve the Rod pose layout as FREE when disabling joints in a view."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        parent = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        child = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        joint = builder.add_joint_rod(
            parent=parent,
            child=child,
            parent_xform=wp.transform(wp.vec3(0.5, 0.0, 0.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(-0.5, 0.0, 0.0), wp.quat_identity()),
        )
        model = builder.finalize(device="cpu")
        view = ModelView(model, "test")
        dof_dim_before = model.joint_dof_dim.numpy()[joint].copy()

        view.disable_joints(wp.array([joint], dtype=int, device="cpu"))

        self.assertFalse(bool(view.joint_enabled.numpy()[joint]))
        self.assertEqual(int(view.joint_type.numpy()[joint]), int(newton.JointType.FREE))
        self.assertEqual(int(model.joint_type.numpy()[joint]), int(newton.JointType.ROD))
        np.testing.assert_array_equal(view.joint_dof_dim.numpy()[joint], dof_dim_before)

    def test_zero_particle_mass(self):
        """zero_particle_mass should zero forward and inverse mass arrays."""
        builder = newton.ModelBuilder()
        builder.add_particle(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0)
        builder.add_particle(pos=(0.1, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=2.0)
        model = builder.finalize(device="cpu")
        view = ModelView(model, "test")

        view.zero_particle_mass(wp.array([1], dtype=int, device="cpu"))

        np.testing.assert_allclose(view.particle_mass.numpy(), [1.0, 0.0])
        np.testing.assert_allclose(view.particle_inv_mass.numpy(), [1.0, 0.0])
        np.testing.assert_allclose(model.particle_mass.numpy(), [1.0, 2.0])

    def test_set_body_inertial_properties(self):
        """set_body_inertial_properties should replace mass and full inertia."""
        view = ModelView(self.model, "test")
        indices = wp.array([1], dtype=int, device="cpu")
        target_mass = wp.array([4.0], dtype=float, device="cpu")
        target_inertia_np = np.array([[[2.0, 0.25, 0.0], [0.25, 3.0, 0.5], [0.0, 0.5, 5.0]]])
        target_inertia = wp.array(target_inertia_np, dtype=wp.mat33, device="cpu")

        view.set_body_inertial_properties(indices, target_mass, target_inertia)

        np.testing.assert_allclose(view.body_mass.numpy()[1], 4.0)
        np.testing.assert_allclose(view.body_inv_mass.numpy()[1], 0.25)
        np.testing.assert_allclose(view.body_inertia.numpy()[1], target_inertia_np[0])
        np.testing.assert_allclose(view.body_inv_inertia.numpy()[1], np.linalg.inv(target_inertia_np[0]), rtol=1.0e-6)

    def test_mark_proxy_bodies(self):
        """mark_proxy_bodies should mark only the view-local body flags."""
        view = ModelView(self.model, "test")
        indices = wp.array([1], dtype=int, device="cpu")
        view.mark_proxy_bodies(indices)

        view_flags = view.body_flags.numpy()
        parent_flags = self.model.body_flags.numpy()
        self.assertEqual(view_flags[0] & int(newton.BodyFlags.PROXY), 0)
        self.assertNotEqual(view_flags[1] & int(newton.BodyFlags.PROXY), 0)
        self.assertEqual(parent_flags[1] & int(newton.BodyFlags.PROXY), 0)

    def test_disable_particles(self):
        """disable_particles should clear only view-local active flags."""
        builder = newton.ModelBuilder()
        builder.add_particle(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0)
        builder.add_particle(pos=(0.1, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0)
        model = builder.finalize(device="cpu")

        view = ModelView(model, "test")
        indices = wp.array([1], dtype=int, device="cpu")
        view.disable_particles(indices)

        active = int(newton.ParticleFlags.ACTIVE)
        view_flags = view.particle_flags.numpy()
        parent_flags = model.particle_flags.numpy()
        self.assertNotEqual(view_flags[0] & active, 0)
        self.assertEqual(view_flags[1] & active, 0)
        self.assertNotEqual(parent_flags[1] & active, 0)

    def test_state_creation(self):
        """view.state() should create a valid State."""
        view = ModelView(self.model, "test")
        state = view.state()
        self.assertEqual(state.body_count, 2)

    def test_state_creation_uses_view_overrides(self):
        """view.state() should clone state-relevant view-local arrays."""
        view = ModelView(self.model, "test")
        body_qd = self.model.body_qd.numpy()
        body_qd[1, 0] = 3.0
        view.body_qd = wp.array(body_qd, dtype=wp.spatial_vector, device="cpu")

        state = view.state()

        np.testing.assert_allclose(state.body_qd.numpy()[1, 0], 3.0)
        self.assertIsNot(state.body_qd, view.body_qd)
        np.testing.assert_allclose(state.body_f.numpy(), np.zeros_like(body_qd))

    def test_state_creation_respects_view_count_overrides(self):
        """view.state() should size state arrays from view-local counts."""
        view = ModelView(self.model, "test")
        view.body_count = 1

        state = view.state()

        self.assertEqual(state.body_count, 1)
        self.assertEqual(state.body_qd.shape[0], 1)
        self.assertEqual(state.body_f.shape[0], 1)

    def test_state_creation_respects_view_zero_count(self):
        """view.state() should clear state fields hidden by view-local counts."""
        view = ModelView(self.model, "test")
        view.body_count = 0

        state = view.state()

        self.assertIsNone(state.body_q)
        self.assertIsNone(state.body_qd)
        self.assertIsNone(state.body_f)

    def test_set_body_mass_rejects_static_to_dynamic_without_inertia(self):
        """set_body_mass should not create finite mass with zero inertia."""
        builder = newton.ModelBuilder()
        builder.add_body(mass=0.0, inertia=wp.mat33(0.0))
        model = builder.finalize(device="cpu")
        view = ModelView(model, "test")

        with self.assertRaisesRegex(ValueError, "set_body_inertial_properties"):
            view.set_body_mass(wp.array([0], dtype=int, device="cpu"), wp.array([1.0], dtype=float, device="cpu"))

    def test_setattr_rejects_unknown_name(self):
        view = ModelView(self.model, "test")
        with self.assertRaisesRegex(AttributeError, "no such attribute"):
            view.not_a_model_field = 0

    def test_setattr_rejects_dtype_mismatch(self):
        view = ModelView(self.model, "test")
        with self.assertRaisesRegex(TypeError, "body_inv_mass"):
            view.body_inv_mass = wp.zeros(2, dtype=int, device="cpu")

    def test_setattr_rejects_ndim_mismatch(self):
        view = ModelView(self.model, "test")
        with self.assertRaisesRegex(TypeError, "body_inv_mass"):
            view.body_inv_mass = wp.zeros((2, 2), dtype=float, device="cpu")

    @unittest.skipUnless(wp.is_cuda_available(), "Requires CUDA")
    def test_setattr_rejects_device_mismatch(self):
        view = ModelView(self.model, "test")
        with self.assertRaisesRegex(TypeError, "body_inv_mass"):
            view.body_inv_mass = wp.zeros(2, dtype=float, device="cuda")

    def test_setattr_rejects_wrong_python_type(self):
        view = ModelView(self.model, "test")
        with self.assertRaisesRegex(TypeError, "body_count"):
            view.body_count = "two"

    def test_setattr_allows_none_when_parent_is_array(self):
        view = ModelView(self.model, "test")
        view.body_inv_mass = None
        self.assertIsNone(view.body_inv_mass)


class TestSolverCoupledContactsAndMPM(unittest.TestCase):
    """Test coupled contact preparation and implicit MPM integration."""

    def test_correct_source_preserves_backward_mpm_collider_velocity(self):
        """Replay backward collider motion and preserve history across masked resets."""
        world = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        SolverImplicitMPM.register_custom_attributes(world)
        world.add_particle((0.12, 0.0, 0.0), (0.0, 0.0, 0.0), mass=1.0, radius=0.01)
        collider = world.add_body(is_kinematic=True)
        world.add_shape_sphere(collider, radius=0.1)
        destination = world.add_body(xform=wp.transform((2.0, 0.0, 0.0), wp.quat_identity()))
        world.add_shape_box(destination, hx=0.1, hy=0.1, hz=0.1)
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        SolverImplicitMPM.register_custom_attributes(builder)
        builder.add_world(world)
        builder.add_world(world)
        model = builder.finalize(device="cpu")
        colliders = [collider, collider + world.body_count]
        destinations = [destination, destination + world.body_count]
        particles = [0, 1]
        config = SolverImplicitMPM.Config(
            separate_worlds=True,
            collider_velocity_mode="backward",
            collider_basis="pic",
            grid_type="dense",
            grid_padding=2,
            voxel_size=0.05,
            solver="jacobi",
            max_iterations=10,
            transfer_scheme="pic",
            warmstart_mode="none",
        )
        coupled = SolverCoupledProxy(
            model,
            entries=[
                SolverCoupled.Entry(
                    "mpm",
                    lambda view: SolverImplicitMPM(view, config=config),
                    particles=particles,
                    bodies=colliders,
                    joints=colliders,
                ),
                SolverCoupled.Entry("dst", SolverXPBD, bodies=destinations, joints=destinations),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[SolverCoupledProxy.Proxy("mpm", "dst", particles=particles, proxy_relaxation=0.0)],
                correct_source=True,
            ),
        )
        state, output, control = model.state(), model.state(), model.control()
        dt = 0.01
        coupled.step(state, output, control, None, dt)
        state, output = output, state
        pose = state.body_q.numpy()
        pose[colliders, 0] = 0.03
        state.body_q.assign(pose)
        coupled.step(state, output, control, None, dt)
        # Each collider advances 3 cm over 10 ms and pushes its particle along the normal.
        np.testing.assert_allclose(output.particle_qd.numpy(), [[3.0, 0.0, 0.0]] * 2, atol=1.0e-4)

        # Keep both colliders at their latest poses. The masked reset must not
        # make the unselected collider repeat its previous motion.
        mask = wp.array([True, False, False], dtype=wp.bool, device=model.device)
        coupled.reset(state, world_mask=mask, flags=0)
        coupled.step(state, output, control, None, dt)
        np.testing.assert_allclose(output.particle_qd.numpy(), 0.0, atol=1.0e-4)

    def test_implicit_mpm_reset_syncs_namespaced_non_in_place_state(self):
        """Verify coupled reset mirrors MPM history into the non-in-place output state."""
        world_builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        SolverImplicitMPM.register_custom_attributes(world_builder)
        world_builder.add_particle(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.05)

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        SolverImplicitMPM.register_custom_attributes(builder)
        builder.add_world(world_builder)
        builder.add_world(world_builder)
        model = builder.finalize(device="cpu")
        config = SolverImplicitMPM.Config(
            separate_worlds=True,
            grid_type="fixed",
            grid_padding=1,
            max_active_cell_count=32,
            max_iterations=1,
            solver="jacobi",
            transfer_scheme="pic",
            warmstart_mode="none",
        )
        coupled = SolverCoupled(
            model=model,
            entries=(
                SolverCoupled.Entry(
                    name="mpm",
                    solver=lambda view: SolverImplicitMPM(view, config=config, enable_timers=False),
                    particles=range(model.particle_count),
                    substeps=2,
                ),
            ),
        )
        entry = coupled._entries["mpm"]
        self.assertFalse(entry.in_place)
        self.assertEqual(entry.substeps, 2)
        self.assertIsNot(entry.state_0, entry.state_1)
        self.assertIsNotNone(entry.state_tmp)

        def assign_history(state, offset):
            count = state.particle_q.shape[0]
            matrices = np.arange(1, count * 9 + 1, dtype=np.float32).reshape(count, 3, 3) + offset
            state.mpm.particle_elastic_strain.assign(matrices)
            state.mpm.particle_transform.assign(matrices + 100.0)
            state.mpm.particle_qd_grad.assign(matrices + 200.0)
            state.mpm.particle_stress.assign(matrices + 300.0)
            state.mpm.particle_Jp.assign(np.arange(2, count + 2, dtype=np.float32) + offset)

        def history(state):
            return {
                "particle_elastic_strain": state.mpm.particle_elastic_strain.numpy().copy(),
                "particle_transform": state.mpm.particle_transform.numpy().copy(),
                "particle_qd_grad": state.mpm.particle_qd_grad.numpy().copy(),
                "particle_stress": state.mpm.particle_stress.numpy().copy(),
                "particle_Jp": state.mpm.particle_Jp.numpy().copy(),
            }

        assign_history(entry.state_0, 0.0)
        assign_history(entry.state_1, 1000.0)
        expected_input = history(entry.state_0)
        expected_output = history(entry.state_1)
        for expected in (expected_input, expected_output):
            expected["particle_elastic_strain"][0] = np.eye(3, dtype=np.float32)
            expected["particle_transform"][0] = np.eye(3, dtype=np.float32)
            expected["particle_qd_grad"][0] = 0.0
            expected["particle_stress"][0] = 0.0
            expected["particle_Jp"][0] = 1.0

        parent_state_0 = model.state()
        parent_state_1 = model.state()
        coupled.reset(parent_state_0, world_mask=wp.array((True, False, False), dtype=wp.bool, device=model.device))

        for name in expected_input:
            np.testing.assert_array_equal(history(entry.state_0)[name], expected_input[name])
            np.testing.assert_array_equal(history(entry.state_1)[name], expected_output[name])

        # Implicit MPM attaches output-only arrays to entry states during a
        # step. Repeated substeps and post-step reset must remain compatible
        # with the persistent custom MPM namespace.
        coupled.reset(parent_state_0)
        coupled.step(parent_state_0, parent_state_1, control=None, contacts=None, dt=1.0e-4)
        self.assertFalse(hasattr(entry.state_0, "collider_ids"))
        self.assertIsInstance(entry.state_1.collider_ids, wp.array)
        coupled.step(parent_state_1, parent_state_0, control=None, contacts=None, dt=1.0e-4)
        self.assertFalse(hasattr(entry.state_0, "collider_ids"))
        coupled.reset(parent_state_0)

        entry.substeps = 3
        real_step = entry.solver.step
        step_count = 0

        def step_with_final_history_marker(state_in, state_out, control, contacts, dt):
            nonlocal step_count
            real_step(state_in, state_out, control, contacts, dt)
            step_count += 1
            if step_count == 3:
                state_out.mpm.particle_Jp.fill_(7.0)

        with mock.patch.object(entry.solver, "step", side_effect=step_with_final_history_marker):
            coupled.step(parent_state_0, parent_state_1, control=None, contacts=None, dt=1.0e-4)

        self.assertEqual(step_count, 3)
        history_after_odd_substeps = history(entry.state_1)
        for name, values in history(entry.state_tmp).items():
            np.testing.assert_array_equal(history_after_odd_substeps[name], values)
        np.testing.assert_array_equal(history_after_odd_substeps["particle_Jp"], np.full(model.particle_count, 7.0))


class TestSolverCoupledResetMask(unittest.TestCase):
    """Test world-selective coupled reset behavior."""

    def test_missing_reset_inputs_zero_selected_transform_and_scalar_rows(self):
        """Zero selected transform and scalar rows when reset inputs are missing."""
        world = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        body = world.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        joint = world.add_joint_free(child=body)
        world.add_articulation([joint])

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_world(world)
        builder.add_world(world)
        model = builder.finalize(device="cpu")
        coupled = SolverCoupled(
            model,
            (
                SolverCoupled.Entry(
                    "recording",
                    _ResetRecordingCopySolver,
                    bodies=range(model.body_count),
                    joints=range(model.joint_count),
                ),
            ),
        )
        entry_state = coupled._entries["recording"].state_0
        body_q_before = np.asarray(
            (
                (1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0),
                (4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 1.0),
            ),
            dtype=np.float32,
        )
        joint_q_before = np.arange(1, model.joint_coord_count + 1, dtype=np.float32)
        entry_state.body_q.assign(body_q_before)
        entry_state.joint_q.assign(joint_q_before)

        state = model.state()
        state.body_q = None
        state.joint_q = None
        coupled.reset(
            state,
            world_mask=wp.array((True, False, False), dtype=wp.bool, device=model.device),
        )

        body_q_expected = body_q_before.copy()
        body_q_expected[0] = 0.0
        np.testing.assert_array_equal(entry_state.body_q.numpy(), body_q_expected)

        joint_q_expected = joint_q_before.copy()
        joint_q_world_start = model.joint_coord_world_start.numpy()
        joint_q_expected[joint_q_world_start[0] : joint_q_world_start[1]] = 0.0
        np.testing.assert_array_equal(entry_state.joint_q.numpy(), joint_q_expected)

    def test_mask_is_forwarded_without_touching_unselected_rows(self):
        """Normalize once, then preserve unselected state and history."""

        def spatial(values):
            return np.repeat(np.asarray(values, dtype=np.float32)[:, None], 6, axis=1)

        cases = (
            ((True, False, False), (1,)),
            ((False, False, True), (0,)),
            ((False, False, False), ()),
        )
        for mask_values, selected_rows in cases:
            with self.subTest(mask=mask_values):
                world = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                world.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
                builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
                builder.add_world(world)
                builder.add_world(world)
                model = builder.finalize(device="cpu")
                coupled = SolverCoupled(
                    model,
                    [SolverCoupled.Entry("recording", _ResetRecordingCopySolver, bodies=range(3), substeps=2)],
                )
                entry = coupled._entries["recording"]
                np.testing.assert_array_equal(entry.view.body_world.numpy(), (-1, 0, 1))

                parent = model.state()
                parent.body_qd.assign(spatial((10.0, 20.0, 30.0)))
                parent.body_f.assign(spatial((11.0, 21.0, 31.0)))
                entry_states = (entry.state_0, entry.state_1, entry.state_tmp)
                before = {}
                for index, entry_state in enumerate(entry_states, start=1):
                    entry_state.body_qd.assign(spatial((100 * index + 1, 100 * index + 2, 100 * index + 3)))
                    entry_state.body_f.assign(spatial((100 * index + 4, 100 * index + 5, 100 * index + 6)))
                    before[entry_state] = {
                        name: getattr(entry_state, name).numpy().copy() for name in ("body_qd", "body_f")
                    }
                parent_before = {name: getattr(parent, name).numpy().copy() for name in ("body_qd", "body_f")}
                coupled._entry_output_state_valid = True
                world_mask = wp.array(mask_values, dtype=wp.bool, device=model.device)

                coupled.reset(parent, world_mask=world_mask, flags=newton.StateFlags.BODY_QD)

                self.assertEqual(len(entry.solver.reset_calls), 1)
                self.assertIs(entry.solver.reset_calls[0][1], world_mask)
                self.assertEqual(entry.solver.reset_calls[0][2], newton.StateFlags.BODY_QD)
                self.assertTrue(coupled.entry_output_state_valid())

                for entry_state in entry_states[:2]:
                    expected_qd = before[entry_state]["body_qd"].copy()
                    expected_qd[list(selected_rows)] = parent_before["body_qd"][list(selected_rows)]
                    np.testing.assert_array_equal(entry_state.body_qd.numpy(), expected_qd)
                    for name in ("body_f",):
                        expected = before[entry_state][name].copy()
                        expected[list(selected_rows)] = 0.0
                        np.testing.assert_array_equal(getattr(entry_state, name).numpy(), expected)
                for name, expected in before[entry.state_tmp].items():
                    np.testing.assert_array_equal(getattr(entry.state_tmp, name).numpy(), expected)
                for name, expected in parent_before.items():
                    np.testing.assert_array_equal(getattr(parent, name).numpy(), expected)

        reset_call_count = len(entry.solver.reset_calls)
        with self.assertRaisesRegex(ValueError, "world_count \\+ 1"):
            coupled.reset(parent, world_mask=wp.array((True, False), dtype=wp.bool, device=model.device), flags=0)
        self.assertEqual(len(entry.solver.reset_calls), reset_call_count)

        model = newton.ModelBuilder().finalize(device="cpu")
        with self.assertRaises(ValueError):
            SolverSemiImplicit(model).reset(
                model.state(),
                world_mask=wp.array((False, False, False), dtype=wp.bool, device=model.device),
            )

    def test_registered_state_attributes_follow_compact_masked_reset(self):
        """Synchronize selected custom STATE rows through compact entry mappings."""

        frequency = newton.Model.AttributeFrequency
        attributes = (
            ("body_history", frequency.BODY, None, "body_world_start"),
            ("coord_history", frequency.JOINT_COORD, "test", "joint_coord_world_start"),
            ("constraint_history", frequency.JOINT_CONSTRAINT, None, "joint_constraint_world_start"),
        )

        def register_state_attributes(builder):
            for name, frequency, namespace, _start_name in attributes:
                builder.add_custom_attribute(
                    newton.ModelBuilder.CustomAttribute(
                        name=name,
                        frequency=frequency,
                        dtype=wp.float32,
                        assignment=newton.Model.AttributeAssignment.STATE,
                        namespace=namespace,
                    )
                )

        def state_value(state, name, namespace):
            return getattr(state, name) if namespace is None else getattr(getattr(state, namespace), name)

        world = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        register_state_attributes(world)
        for _ in range(2):
            body = world.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
            joint = world.add_joint_revolute(parent=-1, child=body, axis=(0.0, 0.0, 1.0))
            world.add_articulation([joint])

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_world(world)
        builder.add_world(world)
        model = builder.finalize(device="cpu")
        coupled = SolverCoupled(
            model,
            (
                SolverCoupled.Entry("other", _ResetRecordingCopySolver, bodies=(0, 2), joints=(0, 2)),
                SolverCoupled.Entry("target", _ResetRecordingCopySolver, bodies=(1, 3), joints=(1, 3)),
            ),
        )
        entry = coupled._entries["target"]
        other = coupled._entries["other"]
        parent = model.state()
        reset_mask = wp.array((False, True, False), dtype=wp.bool, device=model.device)
        np.testing.assert_array_equal(entry.body_local_to_global.numpy(), (1, 3))

        for state, initial in (
            (entry.state_0, 1.0),
            (entry.state_1, 2.0),
            (other.state_0, 3.0),
            (parent, 3.0),
        ):
            for name, _frequency, namespace, _start_name in attributes:
                state_value(state, name, namespace).fill_(initial)

        def reset_selected_custom_state(state, world_mask=None, flags=None):
            del flags
            self.assertIs(world_mask, reset_mask)
            for name, _frequency, namespace, start_name in attributes:
                starts = getattr(entry.view, start_name).numpy()
                selected = slice(int(starts[1]), int(starts[2]))
                value = state_value(state, name, namespace)
                values = value.numpy()
                np.testing.assert_array_equal(values[selected], 1.0)
                values[selected] = 9.0
                value.assign(values)

        with mock.patch.object(entry.solver, "reset", side_effect=reset_selected_custom_state):
            coupled.reset(parent, world_mask=reset_mask, flags=0)

        for name, frequency, namespace, start_name in attributes:
            starts = getattr(entry.view, start_name).numpy()
            selected = slice(int(starts[1]), int(starts[2]))
            self.assertGreater(selected.stop, selected.start)
            for state, initial in ((entry.state_0, 1.0), (entry.state_1, 2.0)):
                value = state_value(state, name, namespace)
                expected = np.full(value.shape, initial, dtype=np.float32)
                expected[selected] = 9.0
                np.testing.assert_array_equal(value.numpy(), expected)

            parent_value = state_value(parent, name, namespace)
            expected_parent = np.full(parent_value.shape, 3.0, dtype=np.float32)
            global_rows = entry.attribute_local_to_global[frequency].numpy()[selected]
            expected_parent[global_rows] = 9.0
            np.testing.assert_array_equal(parent_value.numpy(), expected_parent)


def _coupled_reset_replays_with_mutable_device_mask(test, device):
    """Replay a coupled reset with the current mask in coupled and child kernels."""
    world = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = world.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
    joint = world.add_joint_fixed(parent=-1, child=body)
    world.add_articulation([joint])

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_world(world)
    builder.add_world(world)
    builder.color()
    model = builder.finalize(device=device)
    coupled = SolverCoupled(
        model,
        (
            SolverCoupled.Entry(
                "vbd",
                lambda view: SolverVBD(view, iterations=0),
                bodies=range(model.body_count),
                joints=range(model.joint_count),
            ),
        ),
    )
    solver = coupled.solver("vbd")
    state = model.state()
    defaults = model.body_qd.numpy()

    # Materialize reset kernels before capture.
    coupled.reset(
        state,
        world_mask=wp.array((True, True, False), dtype=wp.bool, device=device),
        flags=newton.StateFlags.BODY_QD,
    )
    state.body_qd.fill_(7.0)
    solver.joint_lambda_lin.fill_(5.0)

    world_mask = wp.zeros(3, dtype=wp.bool, device=device)
    with wp.ScopedCapture(device=device) as capture:
        coupled.reset(state, world_mask=world_mask, flags=newton.StateFlags.BODY_QD)

    np.testing.assert_allclose(state.body_qd.numpy(), 7.0)
    np.testing.assert_allclose(solver.joint_lambda_lin.numpy(), 5.0)

    for selected, (state_marker, lambda_marker) in enumerate(((7.0, 5.0), (9.0, 6.0))):
        with test.subTest(selected_world=selected):
            state.body_qd.fill_(state_marker)
            solver.joint_lambda_lin.fill_(lambda_marker)
            world_mask.assign((selected == 0, selected == 1, False))
            wp.capture_launch(capture.graph)

            expected_state = np.full_like(defaults, state_marker)
            expected_state[selected] = defaults[selected]
            np.testing.assert_allclose(state.body_qd.numpy(), expected_state)

            expected_lambdas = np.full_like(solver.joint_lambda_lin.numpy(), lambda_marker)
            expected_lambdas[selected] = 0.0
            np.testing.assert_allclose(solver.joint_lambda_lin.numpy(), expected_lambdas)


add_function_test(
    TestSolverCoupledResetMask,
    "test_replays_with_mutable_device_mask",
    _coupled_reset_replays_with_mutable_device_mask,
    devices=get_cuda_test_devices(),
)


def test_coupled_model_keeps_reduced_rod(test, device):
    """Keep and rebase all current rod parts after builder collapse reduces the record."""
    builder = newton.ModelBuilder()
    builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
    _add_test_anchored_cable(builder)
    builder.collapse_fixed_joints()
    builder.color()
    model = builder.finalize(device=device)
    coupled = SolverCoupled(
        model,
        entries=[SolverCoupled.Entry(name="rod", solver=SolverVBD, bodies=[1], joints=[1])],
    )
    compact = coupled.view("rod")
    test.assertEqual(compact.curve_label, ["anchored_curve"])
    for kind in ("body", "joint"):
        np.testing.assert_array_equal(getattr(model, f"curve_{kind}_start").numpy(), [1])
        np.testing.assert_array_equal(getattr(model, f"curve_{kind}_end").numpy(), [2])
        np.testing.assert_array_equal(getattr(compact, f"curve_{kind}_start").numpy(), [0])
        np.testing.assert_array_equal(getattr(compact, f"curve_{kind}_end").numpy(), [1])


def test_coupled_model_omits_rod_with_replaced_joint(test, device):
    """Keep the complete rod when another rod's interior joint becomes a FREE root."""
    builder = newton.ModelBuilder()
    for label, y in (("complete", 0.0), ("cut", 1.0)):
        builder.add_rod(
            rod=newton.Rod([(0.1 * i, y, 1.0) for i in range(5)], radius=0.01),
            label=label,
        )
    builder.color()
    model = builder.finalize(device=device)
    coupled = SolverCoupled(
        model,
        entries=[
            SolverCoupled.Entry(
                name="rods",
                solver=SolverVBD,
                bodies=list(range(8)),
                joints=[0, 1, 2, 3, 4, 5, 7],
            )
        ],
    )
    compact = coupled.view("rods")
    test.assertEqual(compact.curve_label, ["complete"])
    test.assertEqual(compact.curve_count, 1)
    for kind in ("body", "joint"):
        np.testing.assert_array_equal(getattr(compact, f"curve_{kind}_start").numpy(), [0])
        np.testing.assert_array_equal(getattr(compact, f"curve_{kind}_end").numpy(), [4])
        np.testing.assert_array_equal(getattr(model, f"curve_{kind}_start").numpy(), [0, 4])
        np.testing.assert_array_equal(getattr(model, f"curve_{kind}_end").numpy(), [4, 8])
    test.assertEqual(model.curve_label, ["complete", "cut"])


class TestSolverCoupledBasic(unittest.TestCase):
    """Test SolverCoupled with two SemiImplicit solvers (simplest case)."""

    def setUp(self):
        builder = newton.ModelBuilder()

        # Two bodies: body 0 owned by solver A, body 1 owned by solver B
        builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.add_body(mass=2.0, inertia=wp.mat33(np.eye(3)))
        builder.add_shape_sphere(body=0, radius=0.1)
        builder.add_shape_sphere(body=1, radius=0.2)

        self.model = builder.finalize(device="cpu")

    def test_routes_body_solver_observables(self):
        """Gather entry-local body observables into parent-model order."""
        coupled = SolverCoupled(
            self.model,
            [
                SolverCoupled.Entry("right", _BodyObservableCopySolver, bodies=[1]),
                SolverCoupled.Entry("left", _BodyObservableCopySolver, bodies=[0]),
            ],
        )
        flags = {
            newton.solvers.SolverBase.ObservableKind.BODY_QDD,
            newton.solvers.SolverBase.ObservableKind.BODY_PARENT_F,
        }
        observables = coupled.observables(coupled.supported_observables)
        self.assertEqual(observables.kinds, flags)
        state_in, state_out = self.model.state(), self.model.state()

        coupled.step(state_in, state_out, None, None, 0.01, observables=observables)

        np.testing.assert_array_equal(observables.body_qdd.numpy()[:, 0], (1.0, 2.0))
        np.testing.assert_array_equal(observables.body_parent_f.numpy()[:, 0], (11.0, 12.0))
        self.assertEqual(set(observables.entry_observables), {"left", "right"})

    def test_body_observable_scatter_preserves_gradients(self):
        """Backpropagate parent-indexed seeds to the matching entry-local buffers."""
        coupled = SolverCoupled(
            self.model,
            [
                SolverCoupled.Entry("right", _BodyObservableCopySolver, bodies=[1]),
                SolverCoupled.Entry("left", _BodyObservableCopySolver, bodies=[0]),
            ],
        )
        flags = newton.solvers.SolverBase.ObservableKind
        observables = coupled.observables(kinds={flags.BODY_QDD, flags.BODY_PARENT_F}, requires_grad=True)
        seeds = np.arange(12, dtype=np.float32).reshape(2, 6)
        with wp.Tape() as tape:
            coupled._reconcile_observables(observables)
        tape.backward(
            grads={
                observables.body_qdd: wp.array(seeds, dtype=wp.spatial_vector, device=self.model.device),
                observables.body_parent_f: wp.array(seeds + 12, dtype=wp.spatial_vector, device=self.model.device),
            }
        )
        for name, body in (("left", 0), ("right", 1)):
            entry = observables.entry_observables[name]
            np.testing.assert_array_equal(entry.body_qdd.grad.numpy(), seeds[body : body + 1])
            np.testing.assert_array_equal(entry.body_parent_f.grad.numpy(), seeds[body : body + 1] + 12)

    def test_select_routes_only_requested_observables(self):
        """Propagate subsets to child solvers and preserve skipped global and local arrays."""
        coupled = SolverCoupled(
            self.model,
            [
                SolverCoupled.Entry("left", _BodyObservableCopySolver, bodies=[0], substeps=2),
                SolverCoupled.Entry("right", _BodyObservableCopySolver, bodies=[1]),
            ],
        )
        flags = newton.solvers.SolverBase.ObservableKind
        observables = coupled.observables(kinds={flags.BODY_QDD, flags.BODY_PARENT_F})
        observables.body_parent_f.fill_(-1.0)
        for entry in observables.entry_observables.values():
            entry.body_parent_f.fill_(-2.0)
        selected = observables.select({flags.BODY_QDD})
        self.assertIs(type(selected), SolverCoupled.Observables)
        self.assertIsNot(selected.entry_observables, observables.entry_observables)
        for name, entry in selected.entry_observables.items():
            self.assertIs(entry.body_qdd, observables.entry_observables[name].body_qdd)
            self.assertIsNone(entry.body_parent_f)

        state_in, state_out = self.model.state(), self.model.state()
        coupled.step(state_in, state_out, None, None, 0.01, observables=selected)
        np.testing.assert_array_equal(observables.body_qdd.numpy()[:, 0], (1.0, 2.0))
        np.testing.assert_array_equal(observables.body_parent_f.numpy(), np.full((2, 6), -1.0))
        for entry in observables.entry_observables.values():
            np.testing.assert_array_equal(entry.body_parent_f.numpy(), np.full(entry.body_parent_f.numpy().shape, -2.0))

        empty = selected.select(set())
        observables.body_qdd.fill_(-3.0)
        coupled.step(state_in, state_out, None, None, 0.01, observables=empty)
        np.testing.assert_array_equal(observables.body_qdd.numpy(), np.full((2, 6), -3.0))
        coupled.step(state_in, state_out, None, None, 0.01, observables=observables)
        np.testing.assert_array_equal(observables.body_parent_f.numpy()[:, 0], (11.0, 12.0))

    def test_observables_skip_entries_without_requests(self):
        """Step entries without requested observables through their legacy step() signature."""
        builder = newton.ModelBuilder()
        builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.add_shape_sphere(body=0, radius=0.1)
        builder.add_particle(pos=(0.0, 0.0, 1.0), vel=(0.0, 0.0, 0.0), mass=1.0)
        model = builder.finalize(device="cpu")
        coupled = SolverCoupled(
            model,
            [
                SolverCoupled.Entry("left", _BodyObservableCopySolver, bodies=[0]),
                SolverCoupled.Entry("particles", _StepCountingCopySolver, particles=[0]),
            ],
        )
        flags = newton.solvers.SolverBase.ObservableKind
        observables = coupled.observables(kinds={flags.BODY_QDD})
        self.assertEqual(observables.entry_observables["particles"].kinds, frozenset())

        state_in, state_out = model.state(), model.state()
        coupled.step(state_in, state_out, None, None, 0.01, observables=observables)

        np.testing.assert_array_equal(observables.body_qdd.numpy()[:, 0], (1.0,))
        self.assertEqual(coupled._entries["particles"].solver.step_count, 1)

    def test_compacted_vbd_view_remaps_same_entry_attachments(self):
        """Compact native attachments only when both endpoints belong to the VBD entry."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        body_a = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        body_b = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.add_particle(pos=wp.vec3(), vel=wp.vec3(), mass=1.0)
        external_particle = builder.add_particle(pos=wp.vec3(), vel=wp.vec3(), mass=1.0)
        owned_particle = builder.add_particle(pos=wp.vec3(), vel=wp.vec3(), mass=1.0)
        builder.add_attachment_particle_body(owned_particle, body_a)
        builder.add_attachment_particle_body(external_particle, body_b)
        builder.color()
        model = builder.finalize(device="cpu")

        coupled = SolverCoupled(
            model,
            (
                SolverCoupled.Entry(
                    "other",
                    _StepCountingCopySolver,
                    particles=(external_particle,),
                ),
                SolverCoupled.Entry(
                    "vbd",
                    lambda view: SolverVBD(view, iterations=0),
                    bodies=(body_a, body_b),
                    particles=(owned_particle,),
                ),
            ),
        )
        view = coupled.view("vbd")

        # The view compacts bodies but keeps every particle visible, so the retained row pairs a
        # view-local body index with the unchanged global particle index.
        self.assertEqual(view.attachment_particle_body_count, 1)
        np.testing.assert_array_equal(view.attachment_particle_body_body.numpy(), [0])
        np.testing.assert_array_equal(view.attachment_particle_body_particle.numpy(), [owned_particle])

    def test_compact_views_hide_cameras(self):
        """Hide cameras from compact entry views, whose body indices no longer match the model."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        body_a = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        body_b = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.add_camera(body_b, label="mounted")
        builder.add_camera(-1, label="fixed")
        external_particle = builder.add_particle(pos=wp.vec3(), vel=wp.vec3(), mass=1.0)
        owned_particle = builder.add_particle(pos=wp.vec3(), vel=wp.vec3(), mass=1.0)
        builder.color()
        model = builder.finalize(device="cpu")

        coupled = SolverCoupled(
            model,
            (
                SolverCoupled.Entry("other", _StepCountingCopySolver, particles=(external_particle,)),
                SolverCoupled.Entry(
                    "vbd",
                    lambda view: SolverVBD(view, iterations=0),
                    bodies=(body_a, body_b),
                    particles=(owned_particle,),
                ),
            ),
        )
        view = coupled.view("vbd")
        self.assertEqual(model.camera_count, 2)
        self.assertEqual(view.camera_count, 0)
        self.assertEqual(view.camera_body.shape[0], 0)
        self.assertEqual(view.camera_label, [])
        self.assertEqual(len(model.camera_label), 2)

    def test_noncompact_views_hide_cross_entry_attachments(self):
        """Filter attachment ownership even when an owned joint's out-of-entry child prevents compaction."""
        world = newton.ModelBuilder()
        body = world.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        other = world.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        root = world.add_joint_free(body)
        world.add_articulation([root, world.add_joint_ball(body, other)])
        particle = world.add_particle(pos=wp.vec3(), vel=wp.vec3(), mass=1.0)
        world.add_attachment_particle_body(particle, body)

        builder = newton.ModelBuilder()
        builder.add_world(world)
        builder.add_world(world)
        builder.color()
        model = builder.finalize(device="cpu")
        body_start = model.body_world_start.numpy()
        joint_start = model.joint_world_start.numpy()
        particle_start = model.particle_world_start.numpy()

        # Each entry owns its world's ball joint but not the joint's child body.
        coupled = SolverCoupled(
            model,
            (
                SolverCoupled.Entry(
                    "world0",
                    _StepCountingCopySolver,
                    bodies=(int(body_start[0]),),
                    joints=(int(joint_start[0]), int(joint_start[0]) + 1),
                    particles=(int(particle_start[0]),),
                ),
                SolverCoupled.Entry(
                    "world1",
                    _StepCountingCopySolver,
                    bodies=(int(body_start[1]),),
                    joints=(int(joint_start[1]), int(joint_start[1]) + 1),
                    particles=(int(particle_start[1]),),
                ),
            ),
        )

        for world_index, name in enumerate(("world0", "world1")):
            view = coupled.view(name)
            self.assertEqual(view.body_count, model.body_count)
            self.assertEqual(view.attachment_particle_body_count, 1)
            np.testing.assert_array_equal(
                view.attachment_particle_body_body.numpy(),
                [body_start[world_index]],
            )
            np.testing.assert_array_equal(
                view.attachment_particle_body_particle.numpy(),
                [particle_start[world_index]],
            )

    def test_rejects_solver_without_coupling_interface_during_construction(self):
        with self.assertRaisesRegex(TypeError, "cannot participate in a coupled simulation"):
            SolverCoupled(
                model=self.model,
                entries=[SolverCoupled.Entry(name="unsupported", solver=SolverBase, bodies=[0])],
            )

    def test_entry_contact_buffer_detects_surface_velocity_layout_change(self):
        """Recreate filtered contacts when surface-velocity allocation changes."""
        contacts = newton.Contacts(1, 0, device="cpu")
        filtered = newton.Contacts(1, 0, device="cpu", rigid_contact_surface_velocity=True)

        self.assertFalse(SolverCoupled._entry_contact_buffer_matches(filtered, contacts))
        self.assertFalse(SolverCoupled._entry_contact_buffer_matches(contacts, filtered))

    def test_entry_contacts_preserves_contact_matching_mode(self):
        """Preserve matching mode metadata when coupled entry buffers are reused."""
        coupled = SolverCoupled(
            model=self.model,
            entries=[
                SolverCoupled.Entry(
                    name="A",
                    solver=SolverSemiImplicit,
                    bodies=[0],
                    shapes=[0],
                )
            ],
        )
        state = self.model.state()
        pipeline = newton.CollisionPipeline(self.model, broad_phase="nxn", contact_matching="latest")
        contacts = pipeline.contacts()
        filtered = coupled.entry_contacts("A", contacts)

        self.assertEqual(filtered.contact_matching_mode, "latest")
        for mode in ("sticky", "disabled"):
            pipeline = newton.CollisionPipeline(
                self.model,
                broad_phase="nxn",
                rigid_contact_max=contacts.rigid_contact_max,
                contact_matching=mode,
            )
            pipeline.collide(state, contacts)
            reused = coupled.entry_contacts("A", contacts)
            self.assertIs(reused, filtered)
            self.assertEqual(reused.contact_matching_mode, mode)

    def test_configure_view_applies_after_compaction(self):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        cloth_body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        soft_body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        positions = (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (1.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 1.0),
            (0.0, 1.0, 1.0),
            (0.0, 0.0, 2.0),
        )
        for position in positions:
            builder.add_particle(pos=wp.vec3(*position), vel=wp.vec3(0.0), mass=1.0)

        builder.add_triangle(i=0, j=1, k=2)
        builder.add_triangle(i=3, j=2, k=1)
        builder.add_edge(i=0, j=3, k=1, l=2)
        builder.add_tetrahedron(i=4, j=5, k=6, l=7)
        model = builder.finalize(device="cpu")
        configured_body_counts = {}
        internal_body_counts = {}

        class _RecordingCoupledSolver(SolverCoupled):
            def _customize_compact_view(self, view: ModelView) -> None:
                internal_body_counts[view.name] = view.body_count

        def configure_soft_view(view: ModelView) -> None:
            configured_body_counts[view.name] = view.body_count
            view.tri_count = 0
            view.edge_count = 0

        def configure_cloth_view(view: ModelView) -> None:
            configured_body_counts[view.name] = view.body_count
            view.tet_count = 0

        coupled = _RecordingCoupledSolver(
            model=model,
            entries=[
                SolverCoupled.Entry(
                    name="soft",
                    solver=_StepCountingCopySolver,
                    bodies=[soft_body],
                    particles=[4, 5, 6, 7],
                    configure_view=configure_soft_view,
                ),
                SolverCoupled.Entry(
                    name="cloth",
                    solver=_StepCountingCopySolver,
                    bodies=[cloth_body],
                    particles=[0, 1, 2, 3],
                    configure_view=configure_cloth_view,
                ),
            ],
        )

        self.assertEqual(internal_body_counts, {"soft": 1, "cloth": 1})
        self.assertEqual(configured_body_counts, {"soft": 1, "cloth": 1})

        soft_view = coupled.view("soft")
        self.assertEqual(soft_view.tri_count, 0)
        self.assertEqual(soft_view.edge_count, 0)
        self.assertEqual(soft_view.tet_count, 1)
        self.assertEqual(soft_view.tri_indices.shape[0], 0)
        self.assertEqual(soft_view.edge_indices.shape[0], 0)
        self.assertEqual(soft_view.tet_indices.shape[0], 1)

        cloth_view = coupled.view("cloth")
        self.assertEqual(cloth_view.tri_count, 2)
        self.assertEqual(cloth_view.edge_count, 1)
        self.assertEqual(cloth_view.tet_count, 0)
        self.assertEqual(cloth_view.tri_indices.shape[0], 2)
        self.assertEqual(cloth_view.edge_indices.shape[0], 1)
        self.assertEqual(cloth_view.tet_indices.shape[0], 0)

    def test_compaction_fallback_reports_reason(self):
        builder = newton.ModelBuilder()
        parent = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        child = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        joint = builder.add_joint_revolute(parent=parent, child=child, axis=(0.0, 0.0, 1.0))
        model = builder.finalize(device="cpu")

        with self.assertLogs("newton._src.solvers.coupled.solver_coupled", level="DEBUG") as logs:
            coupled = SolverCoupled(
                model=model,
                entries=[
                    SolverCoupled.Entry(
                        name="child",
                        solver=SolverSemiImplicit,
                        bodies=[child],
                        joints=[joint],
                    )
                ],
            )

        self.assertRegex("\n".join(logs.output), r"entry 'child'.*joint.*outside.*full model layout")
        self.assertEqual(coupled.view("child").body_count, model.body_count)

    def test_uneven_world_selection_compacts(self):
        """Compact entries that select different rows in different worlds."""
        builder = newton.ModelBuilder()
        bodies = []
        for count in (2, 1):
            builder.begin_world()
            for i in range(count):
                body = builder.add_body(
                    xform=wp.transform(wp.vec3(float(i), 0.0, 1.0), wp.quat_identity()),
                    mass=1.0,
                    inertia=wp.mat33(np.eye(3)),
                )
                bodies.append(body)
            builder.end_world()
        model = builder.finalize(device="cpu")

        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(name="first", solver=SolverFeatherstone, bodies=bodies[:2], joints=[0, 1]),
                SolverCoupled.Entry(name="second", solver=SolverFeatherstone, bodies=bodies[2:], joints=[2]),
            ],
        )

        for name, body_count, world_start in (("first", 2, [0, 2, 2, 2]), ("second", 1, [0, 0, 1, 1])):
            view = coupled.view(name)
            self.assertEqual(view.body_count, body_count)
            self.assertEqual(view.joint_count, body_count)
            self.assertTrue(bool(np.all(view.joint_enabled.numpy())))
            np.testing.assert_array_equal(view.body_world_start.numpy(), world_start)
            np.testing.assert_array_equal(view.joint_world_start.numpy(), world_start)

        state_0, state_1 = model.state(), model.state()
        for _ in range(5):
            coupled.step(state_0, state_1, None, None, 0.01)
            state_0, state_1 = state_1, state_0
        reference_0, reference_1 = model.state(), model.state()
        reference = SolverFeatherstone(model)
        for _ in range(5):
            reference.step(reference_0, reference_1, None, None, 0.01)
            reference_0, reference_1 = reference_1, reference_0
        np.testing.assert_allclose(state_0.body_q.numpy(), reference_0.body_q.numpy(), atol=1.0e-6)

    def test_split_articulation_subtree_gets_free_root_joint_per_world(self):
        """Root an entry's split articulation subtree at a FREE joint in every world.

        The unowned ball joint between the entries is hidden from both views.
        The arm entry's compact view replaces it with a FREE joint that heads
        the remaining revolute subtree, so the reduced-coordinate arm falls
        with the base instead of staying welded in place.
        """
        for device in get_test_devices(mode="basic"):
            with self.subTest(device=device):
                self._check_split_articulation_free_root(device)

    def _check_split_articulation_free_root(self, device):
        """Evaluate and step synthetic roots beside an unrelated child-first articulation."""
        world_count = 2
        template = newton.ModelBuilder()
        inertia = wp.mat33(np.eye(3) * 0.01)
        base = template.add_link(mass=1.0, inertia=inertia)
        upper = template.add_link(
            xform=wp.transform(wp.vec3(0.3, 0.0, 0.0), wp.quat_identity()), mass=1.0, inertia=inertia
        )
        lower = template.add_link(
            xform=wp.transform(wp.vec3(0.6, 0.0, 0.0), wp.quat_identity()), mass=1.0, inertia=inertia
        )
        half = wp.transform(wp.vec3(0.15, 0.0, 0.0), wp.quat_identity())
        half_back = wp.transform(wp.vec3(-0.15, 0.0, 0.0), wp.quat_identity())
        root = template.add_joint_free(base)
        shoulder = template.add_joint_ball(base, upper, parent_xform=half, child_xform=half_back)
        elbow = template.add_joint_revolute(
            upper, lower, axis=(0.0, 1.0, 0.0), parent_xform=half, child_xform=half_back
        )
        template.add_articulation([root, shoulder, elbow])
        unrelated_parent = template.add_link(mass=1.0, inertia=inertia)
        unrelated_child = template.add_link(mass=1.0, inertia=inertia)
        unrelated_joints = [
            template.add_joint_fixed(unrelated_parent, unrelated_child),
            template.add_joint_fixed(-1, unrelated_parent),
        ]
        template.add_articulation(unrelated_joints)
        builder = newton.ModelBuilder()
        builder.replicate(template, world_count)
        model = builder.finalize(device=device)

        bpw, jpw = template.body_count, template.joint_count

        def expand(ids, stride):
            return [w * stride + i for w in range(world_count) for i in ids]

        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(
                    name="base", solver=SolverFeatherstone, bodies=expand([base], bpw), joints=expand([root], jpw)
                ),
                SolverCoupled.Entry(
                    name="arm",
                    solver=SolverFeatherstone,
                    bodies=expand([upper, lower], bpw),
                    joints=expand([elbow], jpw),
                ),
            ],
        )

        view = coupled.view("arm")
        free, revolute = int(newton.JointType.FREE), int(newton.JointType.REVOLUTE)
        np.testing.assert_array_equal(view.joint_type.numpy(), [free, revolute] * world_count)
        np.testing.assert_array_equal(view.joint_parent.numpy(), [-1, 0, -1, 2])
        np.testing.assert_array_equal(view.joint_child.numpy(), [0, 1, 2, 3])
        np.testing.assert_array_equal(view.joint_ancestor.numpy(), [-1, 0, -1, 2])
        np.testing.assert_array_equal(view.joint_world.numpy(), [0, 0, 1, 1])
        np.testing.assert_array_equal(view.articulation_start.numpy(), [0, 2, 4])
        np.testing.assert_array_equal(view.articulation_end.numpy(), [2, 4])
        np.testing.assert_array_equal(view.joint_q_start.numpy(), [0, 7, 8, 15, 16])
        np.testing.assert_array_equal(view.joint_coord_world_start.numpy(), [0, 8, 16, 16])
        np.testing.assert_array_equal(view.joint_dof_world_start.numpy(), [0, 7, 14, 14])
        entry = coupled._entries["arm"]
        np.testing.assert_array_equal(entry.joint_coord_local_to_global.numpy()[:7], [-1] * 7)
        self.assertEqual(entry.joint_dynamics_disabled_local_indices.shape[0], 0)

        # An unrelated articulation's order must not omit the view's synthetic roots.
        state = view.state()
        q, qd = state.joint_q.numpy().copy(), state.joint_qd.numpy().copy()
        expected_q, expected_qd = state.body_q.numpy().copy(), state.body_qd.numpy().copy()
        for world in range(world_count):
            position = np.array([1.0 + 10.0 * world, 2.0, 3.0])
            velocity = np.array([1.0 + world, 2.0, 3.0])
            q[8 * world : 8 * world + 3] = position
            qd[7 * world : 7 * world + 3] = velocity
            expected_q[2 * world, :3] = position
            expected_q[2 * world + 1, :3] = position + np.array([0.3, 0.0, 0.0])
            expected_qd[2 * world : 2 * world + 2, :3] = velocity
        state.joint_q.assign(q)
        state.joint_qd.assign(qd)
        before_q, before_qd = state.body_q.numpy().copy(), state.body_qd.numpy().copy()
        for selection in (
            {"indices": wp.array([0], dtype=int, device=device)},
            {},
            {"joint_mask": wp.array([True] * view.joint_count, dtype=bool, device=device)},
        ):
            state.body_q.assign(before_q)
            state.body_qd.assign(before_qd)
            newton.eval_fk(view, state.joint_q, state.joint_qd, state, **selection)
            selected_bodies = 2 if "indices" in selection else view.body_count
            np.testing.assert_allclose(
                state.body_q.numpy()[:selected_bodies], expected_q[:selected_bodies], atol=1.0e-6
            )
            np.testing.assert_allclose(
                state.body_qd.numpy()[:selected_bodies], expected_qd[:selected_bodies], atol=1.0e-6
            )
            np.testing.assert_array_equal(state.body_q.numpy()[selected_bodies:], before_q[selected_bodies:])
            np.testing.assert_array_equal(state.body_qd.numpy()[selected_bodies:], before_qd[selected_bodies:])

        state_0, state_1 = model.state(), model.state()
        for _ in range(10):
            coupled.step(state_0, state_1, model.control(), None, 1.0 / 120.0)
            state_0, state_1 = state_1, state_0

        body_z = state_0.body_q.numpy()[:, 2].reshape(world_count, bpw)
        self.assertLess(body_z[0, base], -0.01)
        np.testing.assert_allclose(body_z[:, :3], np.full((world_count, 3), body_z[0, base]), atol=1.0e-5)

    def test_split_articulation_free_roots_head_separate_articulations(self):
        """Keep one root per view articulation when a split leaves the original root in the view.

        The chain A-B-C-D alternates entries: the ``outer`` entry owns A with
        its FREE root and the C-D subtree, the ``middle`` entry owns B. Both
        ball joints are hidden, so C's FREE joint heads a new articulation
        holding the C-D revolute while A keeps its own row.
        """
        builder = newton.ModelBuilder()
        inertia = wp.mat33(np.eye(3) * 0.01)
        a, b, c, d = (
            builder.add_link(
                xform=wp.transform(wp.vec3(0.3 * i, 0.0, 0.0), wp.quat_identity()), mass=1.0, inertia=inertia
            )
            for i in range(4)
        )
        half = wp.transform(wp.vec3(0.15, 0.0, 0.0), wp.quat_identity())
        half_back = wp.transform(wp.vec3(-0.15, 0.0, 0.0), wp.quat_identity())
        root = builder.add_joint_free(a)
        ab = builder.add_joint_ball(a, b, parent_xform=half, child_xform=half_back)
        bc = builder.add_joint_ball(b, c, parent_xform=half, child_xform=half_back)
        cd = builder.add_joint_revolute(c, d, axis=(0.0, 1.0, 0.0), parent_xform=half, child_xform=half_back)
        builder.add_articulation([root, ab, bc, cd])
        model = builder.finalize(device="cpu")

        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(name="outer", solver=SolverFeatherstone, bodies=[a, c, d], joints=[root, cd]),
                SolverCoupled.Entry(name="middle", solver=SolverFeatherstone, bodies=[b]),
            ],
        )

        free, revolute = int(newton.JointType.FREE), int(newton.JointType.REVOLUTE)
        outer = coupled.view("outer")
        np.testing.assert_array_equal(outer.joint_type.numpy(), [free, free, revolute])
        np.testing.assert_array_equal(outer.articulation_start.numpy(), [0, 1, 3])
        np.testing.assert_array_equal(outer.joint_ancestor.numpy(), [-1, -1, 1])
        self.assertEqual(outer.max_joints_per_articulation, 2)
        self.assertEqual(outer.max_dofs_per_articulation, 7)
        _assert_single_root_articulations(self, outer)
        _assert_single_root_articulations(self, coupled.view("middle"))

        body_q = _step_coupled(model, coupled)
        self.assertLess(body_q[a, 2], -0.01)
        np.testing.assert_allclose(body_q[:, 2], body_q[a, 2], atol=1.0e-5)
        np.testing.assert_allclose(body_q[:, 0], [0.0, 0.3, 0.6, 0.9], atol=1.0e-5)

    def test_sibling_cuts_get_separate_free_root_articulations(self):
        """Give each owned subtree cut from one hidden parent its own FREE root articulation.

        The ``arms`` entry owns two sibling subtrees of the hub body P. One
        incoming joint is unowned and the other belongs to the ``hub``
        entry; both leave a rootless subtree in the arms view. An unrelated
        rod must keep its ranges when those subtrees reorder the bodies.
        """
        builder = newton.ModelBuilder()
        inertia = wp.mat33(np.eye(3) * 0.01)

        def link(x, y):
            return builder.add_link(
                xform=wp.transform(wp.vec3(x, y, 0.0), wp.quat_identity()), mass=1.0, inertia=inertia
            )

        hub, arm_upper, arm_side, arm_lower = link(0.0, 0.0), link(0.3, 0.0), link(0.0, 0.3), link(0.6, 0.0)
        half_x = wp.transform(wp.vec3(0.15, 0.0, 0.0), wp.quat_identity())
        half_x_back = wp.transform(wp.vec3(-0.15, 0.0, 0.0), wp.quat_identity())
        half_y = wp.transform(wp.vec3(0.0, 0.15, 0.0), wp.quat_identity())
        half_y_back = wp.transform(wp.vec3(0.0, -0.15, 0.0), wp.quat_identity())
        root = builder.add_joint_free(hub)
        shoulder = builder.add_joint_revolute(
            hub, arm_upper, axis=(0.0, 1.0, 0.0), parent_xform=half_x, child_xform=half_x_back
        )
        side = builder.add_joint_revolute(
            hub, arm_side, axis=(1.0, 0.0, 0.0), parent_xform=half_y, child_xform=half_y_back
        )
        elbow = builder.add_joint_revolute(
            arm_upper, arm_lower, axis=(0.0, 1.0, 0.0), parent_xform=half_x, child_xform=half_x_back
        )
        builder.add_articulation([root, shoulder, side, elbow])
        rod_root = builder.joint_count
        rod_bodies, _ = builder.add_rod(rod=newton.Rod([(1.0, 1.0, 0.0), (1.2, 1.0, 0.0)], radius=0.01), label="rod")
        model = builder.finalize(device="cpu")

        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(name="hub", solver=SolverSemiImplicit, bodies=[hub], joints=[root, side]),
                SolverCoupled.Entry(
                    name="arms",
                    solver=SolverFeatherstone,
                    bodies=[arm_upper, arm_side, arm_lower, *rod_bodies],
                    joints=[elbow, rod_root],
                ),
            ],
        )

        free, revolute = int(newton.JointType.FREE), int(newton.JointType.REVOLUTE)
        arms = coupled.view("arms")
        np.testing.assert_array_equal(arms.joint_type.numpy(), [free, revolute, free, free])
        np.testing.assert_array_equal(arms.articulation_start.numpy(), [0, 2, 3, 4])
        self.assertEqual(arms.curve_label, ["rod"])
        self.assertEqual(arms.curve_count, 1)
        for kind in ("body", "joint"):
            np.testing.assert_array_equal(getattr(arms, f"curve_{kind}_start").numpy(), [3])
            np.testing.assert_array_equal(getattr(arms, f"curve_{kind}_end").numpy(), [4])
        _assert_single_root_articulations(self, arms)
        entry = coupled._entries["arms"]
        np.testing.assert_array_equal(entry.body_local_to_global.numpy(), [arm_upper, arm_lower, arm_side, *rod_bodies])

        body_q = _step_coupled(model, coupled)
        self.assertLess(body_q[hub, 2], -0.01)
        np.testing.assert_allclose(body_q[:, 2], body_q[hub, 2], atol=1.0e-5)
        np.testing.assert_allclose(
            body_q[:, :2], [[0.0, 0.0], [0.3, 0.0], [0.0, 0.3], [0.6, 0.0], [1.1, 1.0]], atol=1.0e-5
        )

    @staticmethod
    def _split_pair_model():
        """Return a FREE-rooted parent link with a ball-jointed child link."""
        builder = newton.ModelBuilder()
        inertia = wp.mat33(np.eye(3) * 0.01)
        parent = builder.add_link(mass=1.0, inertia=inertia)
        child = builder.add_link(
            xform=wp.transform(wp.vec3(0.3, 0.0, 0.0), wp.quat_identity()), mass=1.0, inertia=inertia
        )
        root = builder.add_joint_free(parent)
        ball = builder.add_joint_ball(
            parent,
            child,
            parent_xform=wp.transform(wp.vec3(0.15, 0.0, 0.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(-0.15, 0.0, 0.0), wp.quat_identity()),
        )
        builder.add_articulation([root, ball])
        return builder.finalize(device="cpu"), parent, child, root

    def test_hidden_world_joint_warns_without_free_root(self):
        """Keep a hidden non-FREE world joint out of the view and warn that no entry simulates it."""
        builder = newton.ModelBuilder()
        inertia = wp.mat33(np.eye(3) * 0.01)
        arm = builder.add_link(
            xform=wp.transform(wp.vec3(0.5, 0.0, 1.0), wp.quat_identity()), mass=1.0, inertia=inertia
        )
        mount = builder.add_joint_fixed(-1, arm, parent_xform=wp.transform(wp.vec3(0.5, 0.0, 1.0), wp.quat_identity()))
        builder.add_articulation([mount])
        free_body = builder.add_body(mass=1.0, inertia=inertia)
        model = builder.finalize(device="cpu")

        with self.assertLogs("newton._src.solvers.coupled.solver_coupled", level="WARNING") as logs:
            coupled = SolverCoupled(
                model=model,
                entries=[
                    SolverCoupled.Entry(name="arm", solver=SolverFeatherstone, bodies=[arm]),
                    SolverCoupled.Entry(name="free", solver=SolverFeatherstone, bodies=[free_body], joints=[1]),
                ],
            )

        self.assertRegex("\n".join(logs.output), r"entry 'arm'.*world joint.*no entry simulates")
        self.assertEqual(coupled.view("arm").joint_count, 0)
        self.assertIsNone(coupled._entries["arm"].free_root_joints)

    def test_hidden_world_free_joint_gets_free_root(self):
        """Replace a hidden FREE world joint with an identical synthesized one."""
        model, parent, child, _root = self._split_pair_model()

        coupled = SolverCoupled(
            model=model,
            entries=[SolverCoupled.Entry(name="pair", solver=SolverFeatherstone, bodies=[parent, child], joints=[1])],
        )

        view = coupled.view("pair")
        free, ball = int(newton.JointType.FREE), int(newton.JointType.BALL)
        np.testing.assert_array_equal(view.joint_type.numpy(), [free, ball])
        np.testing.assert_array_equal(coupled._entries["pair"].joint_dof_local_to_global.numpy()[:6], -1)
        body_q = _step_coupled(model, coupled)
        self.assertLess(body_q[parent, 2], -0.01)
        np.testing.assert_allclose(body_q[child, 2], body_q[parent, 2], atol=1.0e-5)

    def test_split_articulation_reset_syncs_free_root_state(self):
        """Set synthesized FREE joint coordinates from the reset body state."""
        model, parent, child, root = self._split_pair_model()
        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(name="parent", solver=SolverFeatherstone, bodies=[parent], joints=[root]),
                SolverCoupled.Entry(name="child", solver=SolverFeatherstone, bodies=[child]),
            ],
        )

        state = model.state()
        body_q = state.body_q.numpy()
        body_q[child] = [0.5, -0.2, 0.7, 0.0, 0.0, 0.38268343, 0.92387953]
        state.body_q.assign(body_q)
        body_qd = state.body_qd.numpy()
        body_qd[child] = [0.1, -0.3, 0.2, 0.4, 0.5, -0.6]
        state.body_qd.assign(body_qd)

        coupled.reset(state)

        entry = coupled._entries["child"]
        coord = entry.free_root_joints.layout.coord_local[0]
        dof = entry.free_root_joints.layout.dof_local[0]
        for entry_state in (entry.state_0, entry.state_1):
            np.testing.assert_allclose(entry_state.joint_q.numpy()[coord : coord + 7], body_q[child], atol=1.0e-6)
            np.testing.assert_allclose(entry_state.joint_qd.numpy()[dof : dof + 6], body_qd[child], atol=1.0e-6)

    def test_split_fixed_articulation_gets_free_root(self):
        """Synthesize a FREE root joint when the model has no joint coordinates or DOFs."""
        builder = newton.ModelBuilder()
        inertia = wp.mat33(np.eye(3) * 0.01)
        base = builder.add_link(mass=1.0, inertia=inertia)
        child = builder.add_link(
            xform=wp.transform(wp.vec3(0.3, 0.0, 0.0), wp.quat_identity()), mass=1.0, inertia=inertia
        )
        mount = builder.add_joint_fixed(-1, base)
        weld = builder.add_joint_fixed(
            base, child, parent_xform=wp.transform(wp.vec3(0.3, 0.0, 0.0), wp.quat_identity())
        )
        builder.add_articulation([mount, weld])
        model = builder.finalize(device="cpu")
        self.assertEqual(model.joint_dof_count, 0)

        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(name="base", solver=SolverFeatherstone, bodies=[base], joints=[mount]),
                SolverCoupled.Entry(name="child", solver=SolverFeatherstone, bodies=[child]),
            ],
        )

        view = coupled.view("child")
        np.testing.assert_array_equal(view.joint_type.numpy(), [int(newton.JointType.FREE)])
        np.testing.assert_allclose(view.joint_q.numpy(), [0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        self.assertEqual(view.joint_qd.shape[0], 6)
        body_q = _step_coupled(model, coupled)
        np.testing.assert_allclose(body_q[base, :3], [0.0, 0.0, 0.0], atol=1.0e-6)
        self.assertLess(body_q[child, 2], -0.01)

    @requires(*MUJOCO_MODULES)
    def test_split_articulation_mujoco_child_moves_with_parent(self):
        """Let SolverMuJoCo step a split child through its synthesized FREE root joint."""
        model, parent, child, root = self._split_pair_model()

        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(name="parent", solver=SolverFeatherstone, bodies=[parent], joints=[root]),
                SolverCoupled.Entry(
                    name="child", solver=lambda view: SolverMuJoCo(view, disable_contacts=True), bodies=[child]
                ),
            ],
        )

        body_q = _step_coupled(model, coupled)
        self.assertLess(body_q[parent, 2], -0.01)
        np.testing.assert_allclose(body_q[child, 2], body_q[parent, 2], atol=1.0e-4)

    @requires(*MUJOCO_MODULES)
    def test_uneven_world_selection_solver_error_names_entry(self):
        """Explain uneven entry views when a solver requiring identical worlds rejects them."""
        builder = newton.ModelBuilder()
        bodies = []
        for _ in range(2):
            builder.begin_world()
            bodies.append(builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3))))
            builder.end_world()
        model = builder.finalize(device="cpu")

        with self.assertRaisesRegex(ValueError, r"entry 'mujoco'.*different numbers of bodies.*same selection"):
            SolverCoupled(
                model=model,
                entries=[
                    SolverCoupled.Entry(
                        name="mujoco",
                        solver=lambda view: SolverMuJoCo(view, disable_contacts=True),
                        bodies=bodies[:1],
                        joints=[0],
                    ),
                    SolverCoupled.Entry(name="other", solver=SolverFeatherstone, bodies=bodies[1:], joints=[1]),
                ],
            )

    @staticmethod
    def _seeded_full_surface_contacts(model, corners, particle=None):
        """Build contacts with a face record and an optional particle record."""
        pipeline = newton.CollisionPipeline(
            model, broad_phase="nxn", soft_contact_gap=0.1, enable_rigid_soft_full_surface_contact=True
        )
        contacts = pipeline.contacts()

        def _set(arr, index, value):
            a = arr.numpy()
            a[index] = value
            arr.assign(a)

        contacts.soft_contact_count.assign([1 + int(particle is not None)])
        _set(contacts.soft_contact_particle, 0, -1)
        _set(contacts.soft_contact_indices, 0, list(corners))
        _set(contacts.soft_contact_barycentric, 0, [0.6, 0.3, 0.1])
        _set(contacts.soft_contact_shape, 0, 0)
        _set(contacts.soft_contact_normal, 0, [0.0, 0.0, 1.0])
        if particle is not None:
            _set(contacts.soft_contact_particle, 1, particle)
            _set(contacts.soft_contact_indices, 1, [particle, -1, -1])
            _set(contacts.soft_contact_barycentric, 1, [1.0, 0.0, 0.0])
            _set(contacts.soft_contact_shape, 1, 0)
            _set(contacts.soft_contact_normal, 1, [0.0, 0.0, 1.0])
        return contacts

    @staticmethod
    def _build_box_and_triangle():
        """A free rigid box plus three soft particles forming one triangle."""
        builder = newton.ModelBuilder()
        body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        joint = builder.add_joint_free(child=body)
        builder.add_articulation([joint])
        builder.add_shape_box(body=body, hx=0.1, hy=0.1, hz=0.1)
        particles = [builder.add_particle(wp.vec3(0.0, 0.0, 0.6), wp.vec3(0.0), 0.1, radius=0.0) for _ in range(3)]
        return builder.finalize(device="cpu"), body, joint, particles

    def test_full_surface_records_survive_the_entry_filter(self):
        """Keep a full-surface record owned by a capable entry."""
        model, body, joint, particles = self._build_box_and_triangle()
        contacts = self._seeded_full_surface_contacts(model, particles)
        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(
                    name="A",
                    solver=_FullSurfaceControlRecordingSolver,
                    bodies=[body],
                    joints=[joint],
                    particles=particles,
                )
            ],
        )

        coupled.step(model.state(), model.state(), None, contacts, dt=1.0 / 60.0)

        filtered = coupled._entry_contact_buffers["A"]
        self.assertEqual(int(filtered.soft_contact_count.numpy()[0]), 1, "face record must survive the filter")
        np.testing.assert_array_equal(filtered.soft_contact_indices.numpy()[0], particles)
        np.testing.assert_allclose(filtered.soft_contact_barycentric.numpy()[0], [0.6, 0.3, 0.1])
        self.assertTrue(filtered._enable_rigid_soft_full_surface_contact, "capability marker must be carried over")

    def test_full_surface_records_straddling_entries_are_dropped(self):
        """Drop a full-surface record spanning two capable entries."""
        model, body, joint, particles = self._build_box_and_triangle()
        contacts = self._seeded_full_surface_contacts(model, particles)
        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(
                    name="A",
                    solver=_FullSurfaceControlRecordingSolver,
                    bodies=[body],
                    joints=[joint],
                    particles=particles[:2],
                ),
                SolverCoupled.Entry(name="B", solver=_FullSurfaceControlRecordingSolver, particles=particles[2:]),
            ],
        )

        coupled.step(model.state(), model.state(), None, contacts, dt=1.0 / 60.0)

        for name in ("A", "B"):
            count = int(coupled._entry_contact_buffers[name].soft_contact_count.numpy()[0])
            self.assertEqual(count, 0, f"entry {name} owns only part of the record and must drop it")

    def test_full_surface_contacts_rejected_by_particle_only_entries(self):
        """Reject unsupported full-surface input consistently with standalone solvers."""
        model, body, joint, particles = self._build_box_and_triangle()
        contacts = self._seeded_full_surface_contacts(model, particles, particle=particles[0])
        for solver_type in (SolverXPBD, SolverSemiImplicit):
            with self.subTest(solver=solver_type.__name__):
                coupled = SolverCoupled(
                    model=model,
                    entries=[
                        SolverCoupled.Entry(
                            name="particle_only",
                            solver=solver_type,
                            bodies=[body],
                            joints=[joint],
                            particles=particles,
                        ),
                    ],
                )
                with self.assertRaisesRegex(NotImplementedError, "does not support full-surface"):
                    coupled.step(model.state(), model.state(), None, contacts, dt=1.0 / 60.0)

    def test_full_surface_mesh_contacts_survive_the_entry_filter(self):
        """Filter mesh contacts appended past the candidate replay range."""
        builder = newton.ModelBuilder()
        body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        joint = builder.add_joint_free(child=body)
        builder.add_articulation([joint])
        builder.add_shape_mesh(body=body, mesh=newton.Mesh.create_box(0.5, 0.5, 0.1))
        builder.add_cloth_grid(
            pos=wp.vec3(-0.3, -0.3, 0.105),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=4,
            dim_y=4,
            cell_x=0.15,
            cell_y=0.15,
            mass=0.1,
            particle_radius=0.01,
        )
        model = builder.finalize(device="cpu")
        pipeline = newton.CollisionPipeline(
            model, broad_phase="nxn", soft_contact_gap=0.02, enable_rigid_soft_full_surface_contact=True
        )
        state = model.state()
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        count = int(contacts.soft_contact_count.numpy()[0])
        self.assertGreater(count, contacts.soft_contact_tids.shape[0], "mesh contacts must exceed the replay range")

        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(
                    name="A",
                    solver=_FullSurfaceControlRecordingSolver,
                    bodies=[body],
                    joints=[joint],
                    particles=list(range(model.particle_count)),
                )
            ],
        )
        coupled.step(state, model.state(), None, contacts, dt=1.0 / 60.0)

        # Full-surface entries retain raw rows and their provenance for current-position filtering.
        self.assertEqual(int(contacts.soft_contact_count.numpy()[0]), count)
        filtered = coupled._entry_contact_buffers["A"]
        self.assertEqual(int(filtered.soft_contact_count.numpy()[0]), count)
        mapping = coupled._entry_soft_contact_src_to_dst["A"].numpy()[:count]
        self.assertTrue(np.all(mapping >= 0))
        np.testing.assert_array_equal(
            filtered.soft_contact_indices.numpy()[mapping], contacts.soft_contact_indices.numpy()[:count]
        )
        np.testing.assert_array_equal(
            filtered._soft_contact_mesh_features.numpy()[mapping], contacts._soft_contact_mesh_features.numpy()[:count]
        )
        self.assertIs(filtered._soft_contact_mesh_data, contacts._soft_contact_mesh_data)
        np.testing.assert_array_equal(filtered.soft_contact_tids.numpy()[:count], -1)

    @unittest.skipUnless(wp.is_cuda_available(), "Volume SDFs require CUDA")
    def test_full_surface_sdf_mesh_contacts_survive_the_entry_filter(self):
        """Keep SDF mesh vertex, edge, and face rows of a capable entry."""
        builder = newton.ModelBuilder()
        body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        joint = builder.add_joint_free(child=body)
        builder.add_articulation([joint])
        cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=True)
        cfg.configure_sdf(force_sdf=True)
        builder.add_shape_mesh(body=body, mesh=newton.Mesh.create_box(0.5, 0.5, 0.1), cfg=cfg)
        builder.add_cloth_grid(
            pos=wp.vec3(-0.3, -0.3, 0.105),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=4,
            dim_y=4,
            cell_x=0.15,
            cell_y=0.15,
            mass=0.1,
            particle_radius=0.01,
        )
        model = builder.finalize(device="cuda")
        pipeline = newton.CollisionPipeline(
            model,
            broad_phase="nxn",
            soft_contact_gap=0.02,
            enable_rigid_soft_full_surface_contact=True,
            rigid_soft_full_surface_mesh_backend="sdf",
        )
        np.testing.assert_array_equal(pipeline._soft_sdf_mesh_shapes, [0])
        state = model.state()
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        count = int(contacts.soft_contact_count.numpy()[0])
        indices = contacts.soft_contact_indices.numpy()[:count]
        for kind, mask in (
            ("vertex", indices[:, 1] < 0),
            ("edge", (indices[:, 1] >= 0) & (indices[:, 2] < 0)),
            ("face", indices[:, 2] >= 0),
        ):
            self.assertTrue(np.any(mask), f"expected at least one {kind} row")

        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(
                    name="A",
                    solver=_FullSurfaceControlRecordingSolver,
                    bodies=[body],
                    joints=[joint],
                    particles=list(range(model.particle_count)),
                )
            ],
        )
        coupled.step(state, model.state(), None, contacts, dt=1.0 / 60.0)

        filtered = coupled._entry_contact_buffers["A"]
        self.assertEqual(int(filtered.soft_contact_count.numpy()[0]), count)
        mapping = coupled._entry_soft_contact_src_to_dst["A"].numpy()[:count]
        self.assertTrue(np.all(mapping >= 0))
        np.testing.assert_array_equal(filtered.soft_contact_indices.numpy()[mapping], indices)
        np.testing.assert_array_equal(
            filtered.soft_contact_body_pos.numpy()[mapping], contacts.soft_contact_body_pos.numpy()[:count]
        )
        self.assertTrue(filtered._enable_rigid_soft_full_surface_contact)

    def test_entry_control_arrays_are_mapped_to_local_dofs(self):
        """Entry solvers should receive control arrays in their local DOF namespace."""
        _ControlRecordingSolver.instances.clear()
        builder = newton.ModelBuilder()
        body_a = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        body_b = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        joint_a = builder.add_joint_revolute(parent=-1, child=body_a, axis=(0.0, 0.0, 1.0))
        joint_b = builder.add_joint_revolute(parent=-1, child=body_b, axis=(0.0, 0.0, 1.0))
        builder.add_articulation([joint_a])
        builder.add_articulation([joint_b])
        model = builder.finalize(device="cpu")

        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(name="A", solver=_ControlRecordingSolver, bodies=[body_a], joints=[joint_a]),
                SolverCoupled.Entry(name="B", solver=_ControlRecordingSolver, bodies=[body_b], joints=[joint_b]),
            ],
        )
        control = model.control()
        control.joint_f.assign(np.array([3.0, 7.0], dtype=np.float32))
        control.joint_target_q.assign(np.array([11.0, 13.0], dtype=np.float32))

        coupled.step(model.state(), model.state(), control, contacts=None, dt=1.0 / 60.0)

        solver_a, solver_b = _ControlRecordingSolver.instances
        np.testing.assert_array_equal(solver_a.joint_f[0], np.array([3.0], dtype=np.float32))
        np.testing.assert_array_equal(solver_b.joint_f[0], np.array([7.0], dtype=np.float32))
        np.testing.assert_array_equal(solver_a.joint_target_q[0], np.array([11.0], dtype=np.float32))
        np.testing.assert_array_equal(solver_b.joint_target_q[0], np.array([13.0], dtype=np.float32))

    def test_compacted_joint_targets_use_local_layout(self):
        """Keep joint targets and FK traversal in the compact joint layout."""
        for device in get_test_devices(mode="basic"):
            with self.subTest(device=device):
                self._check_compacted_joint_layout(device)

    def _check_compacted_joint_layout(self, device):
        """Check compact properties and FK using a child-first articulation."""
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        free_body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        free_joint = builder.add_joint_free(child=free_body)
        fixed_body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        fixed_joint = builder.add_joint_fixed(parent=free_body, child=fixed_body)
        builder.add_articulation([free_joint, fixed_joint])
        first_body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        second_body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        second_joint = builder.add_joint_revolute(
            parent=first_body,
            child=second_body,
            axis=(0.0, 1.0, 0.0),
            parent_xform=wp.transform(wp.vec3(0.0, 2.0, 0.0), wp.quat_identity()),
        )
        first_joint = builder.add_joint_revolute(
            parent=-1,
            child=first_body,
            axis=(0.0, 0.0, 1.0),
            parent_xform=wp.transform(wp.vec3(1.0, 0.0, 0.0), wp.quat_identity()),
        )
        builder.add_articulation([second_joint, first_joint])
        model = builder.finalize(device=device)
        model.joint_target_q.assign(np.arange(model.joint_coord_count, dtype=np.float32))

        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(
                    name="revolute",
                    solver=SolverSemiImplicit,
                    bodies=[first_body, second_body],
                    joints=[first_joint, second_joint],
                )
            ],
        )
        view = coupled.view("revolute")

        np.testing.assert_array_equal(view.joint_ancestor.numpy(), [1, -1])
        np.testing.assert_array_equal(view.joint_target_q_start.numpy(), [0, 1, 2])
        np.testing.assert_array_equal(view.joint_target_q.numpy(), [7.0, 8.0])
        self.assertIsNotNone(model._fk_articulation_level_start)
        self.assertGreater(model._fk_level_capacity, 0)
        self.assertIsNone(view._fk_articulation_level_start)
        self.assertIsNone(view._fk_level_joint_start)
        self.assertIsNone(view._fk_level_joints)
        self.assertIsNone(view._fk_level_parent_pos)
        self.assertEqual(view._fk_level_capacity, 0)

        state = view.state()
        state.joint_q.zero_()
        state.joint_qd.assign([2.0, 1.0])
        expected_q = [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0]]
        expected_qd = [[0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [-2.0, 0.0, 0.0, 0.0, 2.0, 1.0]]
        for joint_mask in (None, wp.array([True, True], dtype=wp.bool, device=device)):
            with self.subTest(masked=joint_mask is not None):
                state.body_q.assign(view.body_q)
                state.body_qd.zero_()
                newton.eval_fk(view, state.joint_q, state.joint_qd, state, joint_mask=joint_mask)
                np.testing.assert_allclose(state.body_q.numpy(), expected_q, atol=1.0e-6)
                np.testing.assert_allclose(state.body_qd.numpy(), expected_qd, atol=1.0e-6)

        model.joint_target_q.assign(10.0 + np.arange(model.joint_coord_count, dtype=np.float32))
        model.joint_target_ke.assign(100.0 + np.arange(model.joint_dof_count, dtype=np.float32))
        coupled.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
        np.testing.assert_array_equal(view.joint_target_q.numpy(), [17.0, 18.0])
        np.testing.assert_array_equal(view.joint_target_ke.numpy(), [106.0, 107.0])

        model.joint_armature.fill_(3.0)
        model.mujoco.dof_ref.fill_(0.2)
        rest_q = model.joint_rest_q.numpy()
        rest_q[-2:] = 0.1
        model.joint_rest_q.assign(rest_q)
        model.joint_damping.fill_(0.8)
        model.joint_target_ke.fill_(25.0)
        model.joint_friction.fill_(0.4)
        solref = model.mujoco.solreffriction.numpy()
        solref[:, 0] = -100.0
        solref[:, 1] = -10.0
        model.mujoco.solreffriction.assign(solref)
        solimp = model.mujoco.solimpfriction.numpy()
        solimp[:, 0] = 0.8
        model.mujoco.solimpfriction.assign(solimp)
        coupled.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
        np.testing.assert_allclose(view.joint_friction.numpy(), 0.4)
        np.testing.assert_allclose(view.mujoco.solreffriction.numpy(), solref[-2:])
        np.testing.assert_allclose(view.mujoco.solimpfriction.numpy(), solimp[-2:])
        np.testing.assert_allclose(view.joint_damping.numpy(), 0.8)
        np.testing.assert_allclose(view.joint_target_ke.numpy(), 25.0)
        np.testing.assert_allclose(view.joint_armature.numpy(), 0.0)
        np.testing.assert_allclose(view.mujoco.dof_ref.numpy(), 0.0)
        coupled.notify_model_changed(newton.ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES)
        np.testing.assert_allclose(view.joint_armature.numpy(), 3.0)
        np.testing.assert_allclose(view.mujoco.dof_ref.numpy(), 0.0)
        coupled.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
        np.testing.assert_allclose(view.mujoco.dof_ref.numpy(), 0.0)
        np.testing.assert_allclose(view.joint_rest_q.numpy(), 0.0)
        coupled.notify_model_changed(newton.ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES)
        np.testing.assert_allclose(view.mujoco.dof_ref.numpy(), 0.2)
        np.testing.assert_allclose(view.joint_rest_q.numpy(), 0.1)

    def test_joint_properties_refresh_compacted_targets(self):
        """Refresh position targets in a compact model view."""
        builder = newton.ModelBuilder()
        bodies = [builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3))) for _ in range(2)]
        joints = [builder.add_joint_revolute(parent=-1, child=body, axis=newton.Axis.Z) for body in bodies]
        for joint in joints:
            builder.add_articulation([joint])
        model = builder.finalize(device="cpu")
        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(
                    name="joint",
                    solver=_StepCountingCopySolver,
                    bodies=[bodies[1]],
                    joints=[joints[1]],
                )
            ],
        )
        view = coupled.view("joint")

        model.joint_target_q.assign(np.array([2.0, 3.0], dtype=np.float32))
        np.testing.assert_array_equal(view.joint_target_q.numpy(), [0.0])
        coupled.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
        np.testing.assert_array_equal(view.joint_target_q.numpy(), [3.0])

        model.joint_target_q.assign(np.array([4.0, 5.0], dtype=np.float32))
        coupled.notify_model_changed(newton.ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES)
        np.testing.assert_array_equal(view.joint_target_q.numpy(), [5.0])

    def test_custom_control_arrays_are_mapped_to_entries(self):
        """Custom CONTROL attributes should follow their compact frequency map."""
        _ControlRecordingSolver.instances.clear()
        builder = newton.ModelBuilder()
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="gain",
                frequency=newton.Model.AttributeFrequency.BODY,
                assignment=newton.Model.AttributeAssignment.CONTROL,
                dtype=wp.float32,
            )
        )
        body_a = builder.add_body(
            mass=1.0,
            inertia=wp.mat33(np.eye(3)),
            custom_attributes={"gain": 1.0},
        )
        body_b = builder.add_body(
            mass=1.0,
            inertia=wp.mat33(np.eye(3)),
            custom_attributes={"gain": 2.0},
        )
        model = builder.finalize(device="cpu")
        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(name="A", solver=_ControlRecordingSolver, bodies=[body_a]),
                SolverCoupled.Entry(name="B", solver=_ControlRecordingSolver, bodies=[body_b]),
            ],
        )
        control = model.control()
        control.gain.assign(np.array([3.0, 7.0], dtype=np.float32))

        coupled.step(model.state(), model.state(), control, contacts=None, dt=1.0 / 60.0)

        solver_a, solver_b = _ControlRecordingSolver.instances
        np.testing.assert_array_equal(solver_a.custom_gain[0], [3.0])
        np.testing.assert_array_equal(solver_b.custom_gain[0], [7.0])

    def test_notify_model_changed_refreshes_view_inertial_masks(self):
        """Runtime parent inertial edits should refresh derived view masks."""
        coupled = SolverCoupled(
            model=self.model,
            entries=[
                SolverCoupled.Entry(name="A", solver=_StepCountingCopySolver, bodies=[0]),
                SolverCoupled.Entry(name="B", solver=_StepCountingCopySolver, bodies=[1]),
            ],
        )

        self.model.body_inv_mass.assign(np.array([0.25, 0.125], dtype=np.float32))
        coupled.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)

        view_a_inv_mass = coupled.view("A").body_inv_mass.numpy()
        view_b_inv_mass = coupled.view("B").body_inv_mass.numpy()
        np.testing.assert_allclose(view_a_inv_mass, [0.25])
        np.testing.assert_allclose(view_b_inv_mass, [0.125])

    def test_notify_model_changed_refreshes_compacted_properties(self):
        """Runtime parent property changes should reach compact model arrays."""
        coupled = SolverCoupled(
            model=self.model,
            entries=[
                SolverCoupled.Entry(name="A", solver=_StepCountingCopySolver, bodies=[0]),
                SolverCoupled.Entry(name="B", solver=_StepCountingCopySolver, bodies=[1]),
            ],
        )
        self.model.body_flags.assign(np.array([5, 9], dtype=np.int32))
        self.model.shape_material_mu.assign(np.array([0.25, 0.75], dtype=np.float32))

        coupled.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES | newton.ModelFlags.SHAPE_PROPERTIES)

        np.testing.assert_array_equal(coupled.view("A").body_flags.numpy(), [5])
        np.testing.assert_array_equal(coupled.view("B").body_flags.numpy(), [9])
        np.testing.assert_allclose(coupled.view("A").shape_material_mu.numpy(), [0.25, 0.75])
        np.testing.assert_allclose(coupled.view("B").shape_material_mu.numpy(), [0.25, 0.75])

    def test_compact_shape_namespace_option_is_not_exposed(self):
        """Coupled entries should use the shared global shape namespace."""
        with self.assertRaises(TypeError):
            SolverCoupled.Entry(
                name="A",
                solver=SolverSemiImplicit,
                bodies=[0],
                shapes=[0],
                preserve_shape_ids=False,
            )

    def test_entry_shapes_filter_shape_contact_pairs(self):
        """Entry shape masks should prune explicit contact pairs in each view."""
        self.assertEqual(self.model.shape_contact_pair_count, 1)

        coupled = SolverCoupled(
            model=self.model,
            entries=[
                SolverCoupled.Entry(name="A", solver=SolverSemiImplicit, bodies=[0], shapes=[0]),
                SolverCoupled.Entry(name="B", solver=SolverSemiImplicit, bodies=[1], shapes=[1]),
            ],
        )

        collide = int(newton.ShapeFlags.COLLIDE_SHAPES)
        view_a = coupled.view("A")
        view_b = coupled.view("B")
        flags_a = view_a.shape_flags.numpy()
        flags_b = view_b.shape_flags.numpy()

        self.assertEqual(view_a.shape_flags.shape[0], self.model.shape_count)
        self.assertNotEqual(int(flags_a[0]) & collide, 0)
        self.assertEqual(int(flags_a[1]) & collide, 0)
        np.testing.assert_array_equal(view_a.shape_body.numpy(), np.array([0, -1], dtype=np.int32))
        self.assertEqual(view_a.shape_contact_pair_count, 0)

        self.assertEqual(view_b.shape_flags.shape[0], self.model.shape_count)
        self.assertEqual(int(flags_b[0]) & collide, 0)
        self.assertNotEqual(int(flags_b[1]) & collide, 0)
        np.testing.assert_array_equal(view_b.shape_body.numpy(), np.array([-1, 0], dtype=np.int32))
        self.assertEqual(view_b.shape_contact_pair_count, 0)

        self.assertEqual(self.model.shape_contact_pair_count, 1)

    def test_entries_preserve_global_shape_ids_by_default(self):
        """Entry shape views should keep global shape arrays with hidden dummies."""
        coupled = SolverCoupled(
            model=self.model,
            entries=[
                SolverCoupled.Entry(
                    name="A",
                    solver=SolverSemiImplicit,
                    bodies=[0],
                    shapes=[0],
                ),
                SolverCoupled.Entry(name="B", solver=SolverSemiImplicit, bodies=[1], shapes=[1]),
            ],
        )

        view_a = coupled.view("A")
        flags = view_a.shape_flags.numpy()
        collide = int(newton.ShapeFlags.COLLIDE_SHAPES)

        self.assertEqual(view_a.body_count, 1)
        self.assertEqual(view_a.shape_count, self.model.shape_count)
        self.assertEqual(view_a.shape_flags.shape[0], self.model.shape_count)
        np.testing.assert_array_equal(view_a.shape_body.numpy(), np.array([0, -1], dtype=np.int32))
        self.assertEqual(view_a.body_shapes, {-1: [], 0: [0]})
        self.assertNotEqual(int(flags[0]) & collide, 0)
        self.assertEqual(int(flags[1]) & collide, 0)
        self.assertEqual(view_a.shape_contact_pair_count, 0)

    def test_particle_entry_without_shapes_keeps_global_static_shapes(self):
        """Particle-only entries should inherit global static shapes by default."""
        builder = newton.ModelBuilder()
        ground_shape = builder.add_ground_plane()
        body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        dynamic_shape = builder.add_shape_sphere(body=body, radius=0.1)
        particle = builder.add_particle(pos=(0.0, 0.0, 0.5), vel=(0.0, 0.0, 0.0), mass=1.0)
        model = builder.finalize(device="cpu")

        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(name="particles", solver=SolverSemiImplicit, particles=[particle]),
            ],
        )

        view = coupled.view("particles")
        flags = view.shape_flags.numpy()
        collide_particles = int(newton.ShapeFlags.COLLIDE_PARTICLES)

        self.assertEqual(view.shape_count, model.shape_count)
        self.assertEqual(view.body_shapes[-1], [ground_shape])
        self.assertNotIn(dynamic_shape, view.body_shapes[-1])
        self.assertNotEqual(int(flags[ground_shape]) & collide_particles, 0)
        self.assertEqual(int(flags[dynamic_shape]) & collide_particles, 0)
        body_shape_ids = np.array(view.body_shapes[-1], dtype=int)
        particle_collider_shapes = body_shape_ids[(flags[body_shape_ids] & collide_particles) > 0]
        np.testing.assert_array_equal(particle_collider_shapes, np.array([ground_shape], dtype=int))

    def test_particles_keep_global_connectivity_while_rigid_domains_compact(self):
        """Particle identity mappings must not prevent independent rigid compaction."""
        builder = newton.ModelBuilder()
        for mass in (1.0, 2.0, 3.0):
            body = builder.add_body(mass=mass, inertia=wp.mat33(np.eye(3)))
            builder.add_shape_sphere(body=body, radius=0.1)
        for x in (0.0, 1.0):
            builder.add_particle(pos=(x, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0)
        builder.add_spring(0, 1, ke=1.0, kd=0.1, control=0.0)
        model = builder.finalize(device="cpu")

        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(
                    name="mixed",
                    solver=SolverSemiImplicit,
                    bodies=[2],
                    particles=[0],
                    shapes=[2],
                )
            ],
        )
        view = coupled.view("mixed")

        self.assertEqual(view.body_count, 1)
        self.assertEqual(view.shape_count, model.shape_count)
        np.testing.assert_allclose(view.body_mass.numpy(), model.body_mass.numpy()[2:3])
        np.testing.assert_array_equal(view.shape_body.numpy(), [-1, -1, 0])
        self.assertEqual(view.body_shapes, {-1: [], 0: [2]})

        self.assertEqual(view.particle_count, model.particle_count)
        self.assertEqual(view.spring_count, model.spring_count)
        np.testing.assert_array_equal(view.spring_indices.numpy(), [0, 1])

    def test_preserved_global_shape_ids_remap_hidden_shapes_in_mixed_views(self):
        """Preserved shape ids should not leave hidden shapes attached to omitted bodies."""
        builder = newton.ModelBuilder()
        builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.add_shape_sphere(body=0, radius=0.1)
        builder.add_shape_sphere(body=1, radius=0.1)
        builder.add_particle(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0)
        model = builder.finalize(device="cpu")

        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(
                    name="A",
                    solver=SolverSemiImplicit,
                    bodies=[0],
                    particles=[0],
                    shapes=[0],
                ),
                SolverCoupled.Entry(name="B", solver=SolverSemiImplicit, bodies=[1], shapes=[1]),
            ],
        )

        view_a = coupled.view("A")

        self.assertEqual(view_a.body_count, 1)
        self.assertEqual(view_a.particle_count, 1)
        self.assertEqual(view_a.shape_count, model.shape_count)
        np.testing.assert_array_equal(view_a.shape_body.numpy(), np.array([0, -1], dtype=np.int32))
        self.assertEqual(view_a.body_shapes, {-1: [], 0: [0]})

    def test_proxy_shape_visibility_keeps_proxy_contact_pairs(self):
        """Proxy destination views should keep shape pairs touching proxy bodies."""
        coupled = SolverCoupledProxy(
            model=self.model,
            entries=[
                SolverCoupled.Entry(name="A", solver=SolverSemiImplicit, bodies=[0], shapes=[0]),
                SolverCoupled.Entry(name="B", solver=SolverSemiImplicit, bodies=[1], shapes=[1]),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy(source="A", destination="B", bodies=[0]),
                ],
            ),
        )

        collide = int(newton.ShapeFlags.COLLIDE_SHAPES)
        view_a = coupled.view("A")
        view_b = coupled.view("B")

        self.assertEqual(view_a.shape_contact_pair_count, 0)
        self.assertNotEqual(int(view_b.shape_flags.numpy()[0]) & collide, 0)
        self.assertNotEqual(int(view_b.shape_flags.numpy()[1]) & collide, 0)
        self.assertEqual(view_b.shape_contact_pair_count, 1)
        np.testing.assert_array_equal(view_b.shape_contact_pairs.numpy(), np.array([[0, 1]], dtype=np.int32))

    def test_proxy_harvest_uses_filtered_preserved_shape_contacts(self):
        """Custom proxy harvest should receive the contacts used by the step."""
        _StepCountingCopySolver.instances.clear()
        _ContactRecordingBodyHarvestSolver.instances.clear()

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        ground_shape = builder.add_ground_plane()
        src_body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        src_shape = builder.add_shape_sphere(body=src_body, radius=0.1)
        dst_body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        dst_shape = builder.add_shape_sphere(body=dst_body, radius=0.1)
        hidden_body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        hidden_shape = builder.add_shape_sphere(body=hidden_body, radius=0.1)
        model = builder.finalize(device="cpu")

        coupled = SolverCoupledProxy(
            model=model,
            entries=[
                SolverCoupled.Entry(name="src", solver=_StepCountingCopySolver, bodies=[src_body], shapes=[src_shape]),
                SolverCoupled.Entry(
                    name="dst",
                    solver=_ContactRecordingBodyHarvestSolver,
                    bodies=[dst_body],
                    shapes=[ground_shape, dst_shape],
                ),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy(source="src", destination="dst", bodies=[src_body]),
                ],
            ),
        )

        contacts = newton.Contacts(2, 0, device=model.device)
        contacts.rigid_contact_count.assign(np.array([2], dtype=np.int32))
        contacts.rigid_contact_shape0.assign(np.array([ground_shape, ground_shape], dtype=np.int32))
        contacts.rigid_contact_shape1.assign(np.array([dst_shape, hidden_shape], dtype=np.int32))

        coupled.step(model.state(), model.state(), control=None, contacts=contacts, dt=1.0 / 60.0)

        dst_solver = _ContactRecordingBodyHarvestSolver.instances["dst"]
        self.assertEqual(len(dst_solver.step_contacts), 1)
        self.assertEqual(len(dst_solver.harvest_contacts), 1)
        self.assertIs(dst_solver.harvest_contacts[0], dst_solver.step_contacts[0])
        self.assertIsNot(dst_solver.step_contacts[0], contacts)
        self.assertEqual(int(dst_solver.step_contacts[0].rigid_contact_count.numpy()[0]), 1)
        np.testing.assert_array_equal(dst_solver.rigid_shape1_steps[0], np.array([dst_shape], dtype=np.int32))

    def test_proxy_collision_contacts_bypass_preserved_shape_filter(self):
        """Proxy-local contacts are already generated in the destination view."""
        _StepCountingCopySolver.instances.clear()
        _ContactRecordingBodyHarvestSolver.instances.clear()

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        ground_shape = builder.add_ground_plane()
        src_body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        src_shape = builder.add_shape_sphere(body=src_body, radius=0.1)
        dst_body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        dst_shape = builder.add_shape_sphere(body=dst_body, radius=0.1)
        model = builder.finalize(device="cpu")

        proxy_contacts = newton.Contacts(1, 0, device=model.device)
        proxy_contacts.rigid_contact_count.assign(np.array([1], dtype=np.int32))
        proxy_contacts.rigid_contact_shape0.assign(np.array([ground_shape], dtype=np.int32))
        proxy_contacts.rigid_contact_shape1.assign(np.array([dst_shape], dtype=np.int32))

        pipeline = _FakeProxyCollisionPipeline(model.device, contacts=proxy_contacts)

        def make_pipeline(view):
            del view
            return pipeline

        coupled = SolverCoupledProxy(
            model=model,
            entries=[
                SolverCoupled.Entry(name="src", solver=_StepCountingCopySolver, bodies=[src_body], shapes=[src_shape]),
                SolverCoupled.Entry(
                    name="dst",
                    solver=_ContactRecordingBodyHarvestSolver,
                    bodies=[dst_body],
                    shapes=[ground_shape, dst_shape],
                ),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy(
                        source="src",
                        destination="dst",
                        bodies=[src_body],
                        collision_pipeline=make_pipeline,
                        collide_interval=2,
                    ),
                ],
                iterations=2,
            ),
        )

        coupled.step(model.state(), model.state(), control=None, contacts=None, dt=1.0 / 60.0)

        dst_solver = _ContactRecordingBodyHarvestSolver.instances["dst"]
        self.assertEqual(pipeline.collide_calls, 1)
        self.assertEqual(len(dst_solver.step_contacts), 2)
        self.assertEqual(len(dst_solver.harvest_contacts), 2)
        self.assertTrue(all(contacts is proxy_contacts for contacts in dst_solver.step_contacts))
        self.assertTrue(all(contacts is proxy_contacts for contacts in dst_solver.harvest_contacts))
        self.assertEqual(coupled.get_proxy_collision_state(), {("src", "dst"): 1})

        coupled.reset(
            model.state(),
            world_mask=wp.array((False, False), dtype=wp.bool, device=model.device),
            flags=0,
        )
        coupled.reset(
            model.state(),
            world_mask=wp.array((True, False), dtype=wp.bool, device=model.device),
            flags=0,
        )
        self.assertEqual(pipeline.collide_calls, 1)
        self.assertEqual(coupled.get_proxy_collision_state(), {("src", "dst"): 1})

        coupled.step(model.state(), model.state(), control=None, contacts=None, dt=1.0 / 60.0)
        self.assertEqual(pipeline.collide_calls, 1)
        self.assertEqual(len(dst_solver.step_contacts), 4)
        self.assertEqual(len(dst_solver.harvest_contacts), 4)

        coupled.step(model.state(), model.state(), control=None, contacts=None, dt=1.0 / 60.0)
        self.assertEqual(pipeline.collide_calls, 2)
        self.assertEqual(len(dst_solver.step_contacts), 6)
        self.assertEqual(len(dst_solver.harvest_contacts), 6)

    def test_duplicate_shape_ownership_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "owned by more than one"):
            SolverCoupled(
                model=self.model,
                entries=[
                    SolverCoupled.Entry(name="A", solver=SolverSemiImplicit, bodies=[0], shapes=[0]),
                    SolverCoupled.Entry(name="B", solver=SolverSemiImplicit, bodies=[1], shapes=[0]),
                ],
            )

    def test_step(self):
        """SolverCoupled.step() should advance both bodies."""
        coupled = SolverCoupled(
            model=self.model,
            entries=[
                SolverCoupled.Entry(name="A", solver=SolverSemiImplicit, bodies=[0]),
                SolverCoupled.Entry(name="B", solver=SolverSemiImplicit, bodies=[1]),
            ],
        )

        state_0 = self.model.state()
        state_1 = self.model.state()
        collision_pipeline = newton.CollisionPipeline(self.model)
        contacts = collision_pipeline.contacts()
        collision_pipeline.collide(state_0, contacts)

        # Step and check bodies moved (due to gravity)
        coupled.step(state_0, state_1, control=None, contacts=contacts, dt=1.0 / 60.0)

        q0_before = state_0.body_q.numpy()
        q1_after = state_1.body_q.numpy()

        # Bodies should have fallen under gravity
        for i in range(2):
            self.assertFalse(
                np.allclose(q0_before[i], q1_after[i]),
                f"Body {i} did not move after step",
            )

    def test_entry_in_place_steps_same_state(self):
        """Entries can opt into same-object state input/output stepping."""
        _InPlaceRecordingParticleSolver.instances.clear()
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_particle(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.0)
        model = builder.finalize(device="cpu")

        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(
                    name="particles",
                    solver=lambda v: _InPlaceRecordingParticleSolver(model=v),
                    particles=[0],
                    in_place=True,
                ),
            ],
        )

        state = model.state()

        coupled.step(state, state, control=None, contacts=None, dt=1.0 / 60.0)

        solver = _InPlaceRecordingParticleSolver.instances["particles"]
        self.assertEqual(solver.in_place_calls, [True])
        np.testing.assert_allclose(state.particle_qd.numpy()[0], np.array([0.0, 2.0, 0.0]))

    def test_entry_in_place_substeps_same_state(self):
        """In-place entries can substep without allocating scratch states."""
        _InPlaceRecordingParticleSolver.instances.clear()
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_particle(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.0)
        model = builder.finalize(device="cpu")

        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(
                    name="particles",
                    solver=lambda v: _InPlaceRecordingParticleSolver(model=v),
                    particles=[0],
                    substeps=3,
                    in_place=True,
                ),
            ],
        )

        state = model.state()
        coupled.step(state, state, control=None, contacts=None, dt=0.3)

        solver = _InPlaceRecordingParticleSolver.instances["particles"]
        self.assertEqual(solver.in_place_calls, [True, True, True])
        np.testing.assert_allclose(solver.dt_values, [0.1, 0.1, 0.1])
        np.testing.assert_allclose(state.particle_qd.numpy()[0], np.array([0.0, 6.0, 0.0]))

    def test_entry_scratch_substeps_see_synchronized_proxy_pose(self):
        """Every substep of a non-in-place entry sees the proxy pose synchronized for the coupled step."""
        _ProxyHeightRecordingSolver.instances.clear()
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -10.0))
        source_body = builder.add_body(mass=1.0)
        recorder_body = builder.add_body(mass=1.0)
        model = builder.finalize(device="cpu")

        coupled = SolverCoupledProxy(
            model=model,
            entries=[
                SolverCoupled.Entry(name="source", solver=SolverSemiImplicit, bodies=[source_body]),
                SolverCoupled.Entry(
                    name="recorder",
                    solver=_ProxyHeightRecordingSolver,
                    bodies=[recorder_body],
                    substeps=2,
                    in_place=False,
                ),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy(
                        source="source",
                        destination="recorder",
                        bodies=[source_body],
                        mode="staggered",
                        collision_pipeline=lambda _view: None,
                    )
                ]
            ),
        )

        state_0, state_1 = model.state(), model.state()
        synced_heights = []
        for _ in range(2):
            coupled.step(state_0, state_1, control=None, contacts=None, dt=0.1)
            # Staggered proxies see the source's end-of-step pose.
            synced_heights.append(float(state_1.body_q.numpy()[source_body][2]))
            state_0, state_1 = state_1, state_0

        heights = _ProxyHeightRecordingSolver.instances["recorder"].heights
        np.testing.assert_allclose(heights, np.repeat(synced_heights, 2), atol=1.0e-6)

    def test_particle_views_deactivate_non_owned_particles(self):
        """Each particle owner view should expose only its owned particles as active."""
        builder = newton.ModelBuilder()
        builder.add_particle(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0)
        builder.add_particle(pos=(0.1, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0)
        model = builder.finalize(device="cpu")

        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(name="A", solver=SolverSemiImplicit, particles=[0]),
                SolverCoupled.Entry(name="B", solver=SolverSemiImplicit, particles=[1]),
            ],
        )

        active = int(newton.ParticleFlags.ACTIVE)
        view_a_flags = coupled.view("A").particle_flags.numpy()
        view_b_flags = coupled.view("B").particle_flags.numpy()
        parent_flags = model.particle_flags.numpy()

        self.assertEqual(view_a_flags.shape[0], 2)
        self.assertNotEqual(view_a_flags[0] & active, 0)
        self.assertEqual(view_a_flags[1] & active, 0)
        self.assertEqual(view_b_flags[0] & active, 0)
        self.assertNotEqual(view_b_flags[1] & active, 0)
        self.assertNotEqual(parent_flags[0] & active, 0)
        self.assertNotEqual(parent_flags[1] & active, 0)

    def test_proxy_destination_view_marks_proxy_flags(self):
        """Proxy destination views should expose proxy bodies through body_flags."""
        coupled = SolverCoupledProxy(
            model=self.model,
            entries=[
                SolverCoupled.Entry(name="A", solver=SolverSemiImplicit, bodies=[0]),
                SolverCoupled.Entry(name="B", solver=SolverSemiImplicit, bodies=[1]),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy(source="A", destination="B", bodies=[0]),
                ],
            ),
        )

        view_a = coupled.view("A")
        view_b = coupled.view("B")
        proxy_flag = int(newton.BodyFlags.PROXY)

        self.assertEqual(view_a.body_flags.numpy()[0] & proxy_flag, 0)
        self.assertNotEqual(view_b.body_flags.numpy()[0] & proxy_flag, 0)
        self.assertEqual(self.model.body_flags.numpy()[0] & proxy_flag, 0)
        self.assertGreater(view_b.body_inv_mass.numpy()[0], 0.0)

    def test_proxy_coupling_rejects_more_than_two_entries(self):
        """Generic proxy coupling is currently limited to one solver pair."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        model = builder.finalize(device="cpu")

        with self.assertRaisesRegex(ValueError, "at most two solver entries"):
            SolverCoupledProxy(
                model=model,
                entries=[
                    SolverCoupled.Entry(name="a", solver=SolverSemiImplicit, bodies=[0]),
                    SolverCoupled.Entry(name="b", solver=SolverSemiImplicit, bodies=[1]),
                    SolverCoupled.Entry(name="c", solver=SolverSemiImplicit, bodies=[2]),
                ],
                coupling=SolverCoupledProxy.Config(
                    proxies=[
                        SolverCoupledProxy.Proxy(source="a", destination="b", bodies=[0]),
                    ],
                ),
            )

    def test_proxy_coupling_rejects_invalid_numerical_config(self):
        entries = [
            SolverCoupled.Entry(name="A", solver=SolverSemiImplicit, bodies=[0]),
            SolverCoupled.Entry(name="B", solver=SolverSemiImplicit, bodies=[1]),
        ]

        for mass_scale in (0.0, -1.0, float("inf"), float("nan")):
            with self.subTest(mass_scale=mass_scale), self.assertRaisesRegex(ValueError, "mass_scale"):
                SolverCoupledProxy(
                    model=self.model,
                    entries=entries,
                    coupling=SolverCoupledProxy.Config(
                        proxies=[
                            SolverCoupledProxy.Proxy(
                                source="A",
                                destination="B",
                                bodies=[0],
                                mass_scale=mass_scale,
                            )
                        ]
                    ),
                )

        for iterations in (0, -1, 1.5, float("nan")):
            with self.subTest(iterations=iterations), self.assertRaisesRegex(ValueError, "iterations"):
                SolverCoupledProxy(
                    model=self.model,
                    entries=entries,
                    coupling=SolverCoupledProxy.Config(
                        proxies=[SolverCoupledProxy.Proxy(source="A", destination="B", bodies=[0])],
                        iterations=iterations,
                    ),
                )

        for collide_interval in (0, -1, 1.5, float("nan")):
            with (
                self.subTest(collide_interval=collide_interval),
                self.assertRaisesRegex(ValueError, "collide_interval"),
            ):
                SolverCoupledProxy(
                    model=self.model,
                    entries=entries,
                    coupling=SolverCoupledProxy.Config(
                        proxies=[
                            SolverCoupledProxy.Proxy(
                                source="A",
                                destination="B",
                                bodies=[0],
                                collision_pipeline=lambda model: None,
                                collide_interval=collide_interval,
                            )
                        ]
                    ),
                )

    def test_proxy_coupling_rejects_unowned_source_body(self):
        with self.assertRaisesRegex(ValueError, "owned by source entry"):
            SolverCoupledProxy(
                model=self.model,
                entries=[
                    SolverCoupled.Entry(name="A", solver=SolverSemiImplicit, bodies=[0]),
                    SolverCoupled.Entry(name="B", solver=SolverSemiImplicit, bodies=[1]),
                ],
                coupling=SolverCoupledProxy.Config(
                    proxies=[SolverCoupledProxy.Proxy(source="A", destination="B", bodies=[1])]
                ),
            )

    def test_proxy_coupling_rejects_destination_owned_proxy_body(self):
        """Proxy body ids must not alias bodies owned by the destination."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        body0 = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        body1 = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        model = builder.finalize(device="cpu")

        with self.assertRaisesRegex(ValueError, "owned by destination entry"):
            SolverCoupledProxy(
                model=model,
                entries=[
                    SolverCoupled.Entry(name="src", solver=SolverSemiImplicit, bodies=[body0]),
                    SolverCoupled.Entry(name="dst", solver=SolverSemiImplicit, bodies=[body1]),
                ],
                coupling=SolverCoupledProxy.Config(
                    proxies=[
                        SolverCoupledProxy.Proxy(
                            source="src",
                            destination="dst",
                            bodies=[body0],
                            proxy_bodies=[body1],
                        ),
                    ],
                ),
            )

    def test_proxy_coupling_rejects_destination_owned_proxy_particle(self):
        """Proxy particle ids must not alias particles owned by the destination."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        particle0 = builder.add_particle(
            pos=(0.0, 0.0, 0.0),
            vel=(0.0, 0.0, 0.0),
            mass=1.0,
        )
        particle1 = builder.add_particle(
            pos=(1.0, 0.0, 0.0),
            vel=(0.0, 0.0, 0.0),
            mass=1.0,
        )
        model = builder.finalize(device="cpu")

        with self.assertRaisesRegex(ValueError, "owned by destination entry"):
            SolverCoupledProxy(
                model=model,
                entries=[
                    SolverCoupled.Entry(name="src", solver=SolverSemiImplicit, particles=[particle0]),
                    SolverCoupled.Entry(name="dst", solver=SolverSemiImplicit, particles=[particle1]),
                ],
                coupling=SolverCoupledProxy.Config(
                    proxies=[
                        SolverCoupledProxy.Proxy(
                            source="src",
                            destination="dst",
                            particles=[particle0],
                            proxy_particles=[particle1],
                        ),
                    ],
                ),
            )

    def test_coupled_empty_ranges_and_partial_curves(self):
        """Keep empty joint ranges but omit a curve whose bodies are only partly selected."""
        builder = newton.ModelBuilder()
        builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        segment, _ = builder.add_rod(
            rod=newton.Rod([(0.0, 0.0, 1.0), (0.1, 0.0, 1.0)], radius=0.02),
            label="segment",
            wrap_in_articulation=False,
        )
        curve, _ = _add_curve(builder, label="partial")
        model = builder.finalize(device="cpu")
        coupled = SolverCoupled(
            model,
            entries=[SolverCoupled.Entry(name="selected", solver=SolverSemiImplicit, bodies=[*segment, curve[0]])],
        )
        view = coupled.view("selected")
        self.assertEqual(view.curve_label, ["segment"])
        np.testing.assert_array_equal(view.curve_body_start.numpy(), [0])
        np.testing.assert_array_equal(view.curve_body_end.numpy(), [1])
        np.testing.assert_array_equal(view.curve_joint_start.numpy(), [0])
        np.testing.assert_array_equal(view.curve_joint_end.numpy(), [0])
        np.testing.assert_array_equal(model.curve_joint_start.numpy(), [1, 1])

    def test_coupled_model_rebases_complete_deformable_objects(self):
        """Expose only complete curves and remap their ranges in a compact solver model."""
        builder = newton.ModelBuilder()
        _add_curve(builder, label="hidden")
        bodies, _ = _add_curve(builder, label="selected")
        _add_surface(builder, label="cloth")
        _add_volume(builder, label="toy")
        builder.add_custom_frequency(newton.ModelBuilder.CustomFrequency(name="curve"))
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(name="custom_curve_tag", dtype=wp.int32, frequency="curve")
        )
        builder.add_custom_values(custom_curve_tag=10)
        builder.add_custom_values(custom_curve_tag=20)
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="owning_curve",
                dtype=wp.int32,
                frequency=newton.Model.AttributeFrequency.BODY,
                references=newton.Model.AttributeFrequency.CURVE,
                values={0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1},
            )
        )
        builder.color()
        model = builder.finalize(device="cpu")
        # Include the articulation root, not just the rod's returned connecting joints.
        joints = list(range(int(model.curve_joint_start.numpy()[1]), int(model.curve_joint_end.numpy()[1])))
        coupled = SolverCoupled(
            model,
            entries=[
                SolverCoupled.Entry(name="cable", solver=SolverVBD, bodies=bodies, joints=joints),
                SolverCoupled.Entry(
                    name="particles", solver=SolverSemiImplicit, particles=list(range(model.particle_count))
                ),
            ],
        )

        cable = coupled.view("cable")
        self.assertEqual(cable.curve_count, 1)
        self.assertEqual(cable.curve_label, ["selected"])
        np.testing.assert_array_equal(cable.curve_body_start.numpy(), [0])
        np.testing.assert_array_equal(cable.curve_body_end.numpy(), [3])
        np.testing.assert_array_equal(cable.curve_joint_start.numpy(), [0])
        np.testing.assert_array_equal(cable.curve_joint_end.numpy(), [3])
        np.testing.assert_array_equal(cable.owning_curve.numpy(), [0, 0, 0])
        self.assertEqual((cable.surface_count, cable.volume_count), (0, 0))
        self.assertEqual(cable.surface_label, [])
        self.assertEqual(cable.volume_particle_start.shape, (0,))

        particles = coupled.view("particles")
        self.assertEqual(particles.curve_count, 0)
        self.assertEqual(particles.curve_label, [])
        self.assertEqual(particles.surface_label, ["cloth"])
        self.assertEqual(particles.volume_label, ["toy"])
        np.testing.assert_array_equal(particles.surface_particle_start.numpy(), [0])
        np.testing.assert_array_equal(particles.volume_particle_start.numpy(), [4])
        self.assertEqual(model.curve_label, ["hidden", "selected"])
        np.testing.assert_array_equal(model.curve_body_start.numpy(), [0, 3])


add_function_test(
    TestSolverCoupledBasic,
    "test_coupled_model_keeps_reduced_rod",
    test_coupled_model_keeps_reduced_rod,
    devices=get_test_devices(),
)

add_function_test(
    TestSolverCoupledBasic,
    "test_coupled_model_omits_rod_with_replaced_joint",
    test_coupled_model_omits_rod_with_replaced_joint,
    devices=get_test_devices(),
)


class TestSolverMuJoCoCouplingHooks(unittest.TestCase):
    """MuJoCo-specific coupling hook behavior."""

    def test_gravity_acceleration_kernel_uses_global_gravity(self):
        """Use dedicated global gravity in the multi-world coupling kernel."""
        for device in get_test_devices():
            with self.subTest(device=device):
                gravity = wp.array(
                    ((0.0, 0.0, -1.0), (0.0, 0.0, -5.0), (0.0, 0.0, -3.0)),
                    dtype=wp.vec3,
                    device=device,
                )
                body_world = wp.array((-1, 0, 1), dtype=wp.int32, device=device)
                body_gravity_scale = wp.ones(3, dtype=wp.float32, device=device)
                mjc_body_to_newton = wp.array(((1,), (2,)), dtype=wp.int32, device=device)
                body_gravcomp = wp.array(((0.0,), (0.5,)), dtype=float, device=device)
                acceleration = wp.empty(3, dtype=wp.vec3, device=device)

                wp.launch(
                    eval_mujoco_coupling_gravity_acceleration_kernel,
                    dim=3,
                    inputs=[gravity, body_world, body_gravity_scale, mjc_body_to_newton, body_gravcomp, 0, 1, 1],
                    outputs=[acceleration],
                    device=device,
                )

                np.testing.assert_allclose(
                    acceleration.numpy(),
                    ((0.0, 0.0, -3.0), (0.0, 0.0, -1.0), (0.0, 0.0, -2.5)),
                    atol=1.0e-6,
                )

    @requires(*MUJOCO_MODULES)
    def test_effective_inertia_preserves_anisotropic_free_body_inertia(self):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        body = builder.add_link(
            mass=2.0,
            inertia=wp.mat33(1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.5),
        )
        joint = builder.add_joint_free(child=body)
        builder.add_articulation([joint])
        model = builder.finalize(device="cpu")
        solver = SolverMuJoCo(model=model, iterations=1, disable_contacts=True)

        endpoint_kind = wp.array([int(CouplingEndpointKind.BODY)], dtype=int, device=model.device)
        endpoint_index = wp.array([body], dtype=int, device=model.device)
        endpoint_local_pos = wp.zeros(1, dtype=wp.vec3, device=model.device)
        effective_mass = wp.empty(1, dtype=float, device=model.device)
        effective_inertia = wp.empty(1, dtype=wp.mat33, device=model.device)
        solver.coupling_eval_effective_mass_block(
            endpoint_kind,
            endpoint_index,
            endpoint_local_pos,
            effective_mass,
            effective_inertia,
        )

        np.testing.assert_allclose(effective_mass.numpy(), model.body_mass.numpy(), rtol=1.0e-5)
        np.testing.assert_allclose(effective_inertia.numpy(), model.body_inertia.numpy(), rtol=1.0e-5)

    @requires(*MUJOCO_MODULES)
    def test_proxy_effective_mass_follows_armature(self):
        """Refresh a MuJoCo source's proxy mass after an armature change."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01))
        joint = builder.add_joint_revolute(
            parent=-1,
            child=body,
            axis=newton.Axis.Z,
            child_xform=wp.transform((-1.0, 0.0, 0.0), wp.quat_identity()),
        )
        builder.add_articulation([joint])
        model = builder.finalize(device="cpu")
        coupled = SolverCoupledProxy(
            model=model,
            entries=[
                SolverCoupled.Entry(
                    name="src",
                    solver=lambda view: SolverMuJoCo(view, disable_contacts=True),
                    bodies=[body],
                    joints=[joint],
                ),
                SolverCoupled.Entry(name="dst", solver=_StepCountingCopySolver),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[SolverCoupledProxy.Proxy(source="src", destination="dst", bodies=[body])]
            ),
        )
        proxy = int(coupled._proxy_mappings[0].proxy_ids_local.numpy()[0])

        def proxy_mass():
            return float(coupled.view("dst").body_mass.numpy()[proxy])

        before = proxy_mass()
        model.joint_armature.fill_(100.0)
        coupled.notify_model_changed(newton.ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES)
        self.assertGreater(proxy_mass(), 10.0 * before)

    @requires(*MUJOCO_MODULES)
    def test_gravity_acceleration_hook_uses_body_gravcomp(self):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -10.0), up_axis=newton.Axis.Z)
        SolverMuJoCo.register_custom_attributes(builder)

        body0 = builder.add_link(
            mass=1.0,
            inertia=wp.mat33(np.eye(3)),
            custom_attributes={"mujoco:gravcomp": 0.0},
        )
        body1 = builder.add_link(
            mass=1.0,
            inertia=wp.mat33(np.eye(3)),
            custom_attributes={"mujoco:gravcomp": 0.5},
        )
        body2 = builder.add_link(
            mass=1.0,
            inertia=wp.mat33(np.eye(3)),
            custom_attributes={"mujoco:gravcomp": 1.0},
        )
        builder.add_shape_box(body=body0, hx=0.05, hy=0.05, hz=0.05)
        builder.add_shape_box(body=body1, hx=0.05, hy=0.05, hz=0.05)
        builder.add_shape_box(body=body2, hx=0.05, hy=0.05, hz=0.05)
        joint0 = builder.add_joint_revolute(parent=-1, child=body0, axis=(0.0, 0.0, 1.0))
        joint1 = builder.add_joint_revolute(parent=body0, child=body1, axis=(0.0, 1.0, 0.0))
        joint2 = builder.add_joint_revolute(parent=body1, child=body2, axis=(1.0, 0.0, 0.0))
        builder.add_articulation([joint0, joint1, joint2])
        model = builder.finalize(device="cpu")

        solver = SolverMuJoCo(model=model, iterations=1, disable_contacts=True)
        body_acceleration = wp.empty(model.body_count, dtype=wp.vec3, device=model.device)
        solver.coupling_eval_gravity_acceleration(body_acceleration, None)

        np.testing.assert_allclose(
            body_acceleration.numpy(),
            np.array([[0.0, 0.0, -10.0], [0.0, 0.0, -5.0], [0.0, 0.0, 0.0]], dtype=np.float32),
            atol=1.0e-6,
        )

        model.mujoco.gravcomp.assign(np.array([0.25, 0.5, 0.75], dtype=np.float32))
        solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
        solver.coupling_eval_gravity_acceleration(body_acceleration, None)

        np.testing.assert_allclose(
            body_acceleration.numpy(),
            np.array([[0.0, 0.0, -7.5], [0.0, 0.0, -5.0], [0.0, 0.0, -2.5]], dtype=np.float32),
            atol=1.0e-6,
        )

        # A global body that shares the MuJoCo world with world 0 follows world 0's gravity.
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -10.0))
        builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.begin_world()
        builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.end_world()
        model = builder.finalize(device="cpu")
        solver = SolverMuJoCo(model=model, iterations=1, disable_contacts=True)
        model.set_gravity((0.0, 0.0, -4.0), world=-1)
        solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)
        body_acceleration = wp.empty(model.body_count, dtype=wp.vec3, device=model.device)
        solver.coupling_eval_gravity_acceleration(body_acceleration, None)
        np.testing.assert_allclose(body_acceleration.numpy(), [[0.0, 0.0, -10.0]] * 2, atol=1.0e-6)


def _coupled_vbd_reset_preserves_pose_history(test, device):
    """Preserve VBD pose history across coupled masked/full resets and restarts."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))

    def add_free_body(*, is_kinematic=False):
        body = builder.add_link(
            mass=1.0,
            inertia=wp.mat33(np.eye(3)),
            is_kinematic=is_kinematic,
        )
        joint = builder.add_joint_free(child=body)
        builder.add_articulation([joint])
        return body, joint

    builder.begin_world()
    dynamic_body, dynamic_joint = add_free_body()
    proxy_body, _ = add_free_body()
    builder.end_world()
    builder.begin_world()
    kinematic_body, kinematic_joint = add_free_body(is_kinematic=True)
    builder.end_world()
    builder.color()
    model = builder.finalize(device=device)

    coupled = SolverCoupledProxy(
        model=model,
        entries=[
            SolverCoupled.Entry(
                name="vbd",
                solver=lambda view: SolverVBD(view, iterations=0),
                bodies=[dynamic_body, kinematic_body],
                joints=[dynamic_joint, kinematic_joint],
            ),
            SolverCoupled.Entry(name="copy", solver=_StepCountingCopySolver),
        ],
        coupling=SolverCoupledProxy.Config(
            proxies=[
                SolverCoupledProxy.Proxy(
                    source="vbd",
                    destination="copy",
                    bodies=[dynamic_body],
                    proxy_bodies=[proxy_body],
                )
            ],
            iterations=2,
        ),
    )

    source_bodies = np.array([dynamic_body, kinematic_body])
    state_in = model.state()
    state_out = model.state()
    dt = 1.0e-2
    model_q = model.body_q.numpy().copy()
    model_qd = model.body_qd.numpy().copy()

    # Establish VBD's first-step pose baseline away from the model defaults.
    initial_q = model_q.copy()
    initial_q[source_bodies, 0] = [3.0, 4.0]
    state_in.body_q.assign(initial_q)
    state_in.body_qd.zero_()
    coupled.step(state_in, state_out, None, None, dt)
    np.testing.assert_allclose(state_out.body_q.numpy()[source_bodies], initial_q[source_bodies], atol=1.0e-6)
    np.testing.assert_allclose(state_out.body_qd.numpy()[source_bodies], 0.0, atol=1.0e-5)
    state_in, state_out = state_out, state_in

    # Reset world 1 while retaining world 0's authored displacement as motion.
    moved_q = state_in.body_q.numpy().copy()
    moved_q[source_bodies, 0] += 1.0
    state_in.body_q.assign(moved_q)
    state_in.body_qd.zero_()
    coupled.reset(
        state_in,
        world_mask=wp.array([False, True, False], dtype=wp.bool, device=device),
        flags=0,
    )
    steps_before = coupled.solver("copy").step_count
    coupled.step(state_in, state_out, None, None, dt)
    test.assertEqual(coupled.solver("copy").step_count, steps_before + 2)

    np.testing.assert_allclose(state_out.body_q.numpy()[source_bodies], moved_q[source_bodies], atol=1.0e-6)
    qd = state_out.body_qd.numpy()
    np.testing.assert_allclose(qd[dynamic_body, 0], 1.0 / dt, rtol=1.0e-5, atol=1.0e-3)
    np.testing.assert_allclose(qd[kinematic_body], 0.0, atol=1.0e-5)

    # Default reset restores model state and rebaselines both source bodies.
    state_in, state_out = state_out, state_in
    coupled.reset(state_in)
    coupled.step(state_in, state_out, None, None, dt)
    np.testing.assert_allclose(state_out.body_q.numpy()[source_bodies], model_q[source_bodies], atol=1.0e-6)
    np.testing.assert_allclose(state_out.body_qd.numpy()[source_bodies], model_qd[source_bodies], atol=1.0e-5)


def _harvest_wrench_on_one_proxy_body(buffer_size, particle_count, depth=0.01, radius=0.05, dt=1.0 / 60.0):
    """Harvest the proxy wrench for one body pressed by ``particle_count`` identical soft contacts.

    The particles sit at the same depth on a flat, uniform face, so every contact carries the same
    force and any subset of them of a given size sums to the same linear reaction. The body is
    heavy enough that a single step leaves that geometry intact.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_body(mass=1.0e6, inertia=wp.mat33(np.eye(3) * 1.0e6))
    builder.add_shape_box(
        body=body,
        hx=5.0,
        hy=5.0,
        hz=0.5,
        xform=wp.transform(wp.vec3(0.0, 0.0, -0.5), wp.quat_identity()),
    )
    for i in range(particle_count):
        builder.add_particle(
            pos=(2.0 * radius * (i - 0.5 * (particle_count - 1)), 0.0, radius - depth),
            vel=(0.0, 0.0, 0.0),
            mass=1.0,
            radius=radius,
        )
    builder.color()
    model = builder.finalize(device="cpu")

    solver = SolverVBD(
        model=model,
        iterations=1,
        integrate_with_external_rigid_solver=False,
        rigid_body_particle_contact_buffer_size=buffer_size,
    )
    state_in = model.state()
    state_out = model.state()
    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()
    collision_pipeline.collide(state_in, contacts)
    solver.step(state_in, state_out, control=None, contacts=contacts, dt=dt)

    out_body_f = wp.zeros(1, dtype=wp.spatial_vector, device=model.device)
    solver.coupling_harvest_proxy_wrenches(
        wp.array([0], dtype=int, device=model.device),
        out_body_f,
        body_qd_before=state_in.body_qd,
        state=state_in,
        state_out=state_out,
        contacts=contacts,
        dt=dt,
    )
    return {
        "soft_contact_count": int(contacts.soft_contact_count.numpy()[0]),
        "listed": int(solver.body_particle_contact_counts.numpy()[0]),
        "overflow_max": int(solver.body_particle_contact_overflow_max.numpy()[0]),
        "wrench": out_body_f.numpy()[0],
    }


def _harvest_comoving_proxy_contact(
    proxy, vbd_substeps, contact_kd, speed=1.0, particle_speed=None, depth=1.0e-3, radius=0.05, dt=0.01
):
    """Harvest the proxy force of one particle resting on a box that moves up at ``speed``.

    Without gravity, the particle slightly penetrates the box top and moves up at
    ``particle_speed``, which defaults to ``speed`` (no relative motion). The VBD entry uses
    closing-only contact damping, so the penalty can push the particle out freely. With ``proxy="body"``
    the box is the proxy and the VBD destination entry simulates the particle; the harvested
    proxy-body force is returned. With ``proxy="particle"`` the roles are swapped and the
    harvested proxy-particle force is returned.
    """
    if particle_speed is None:
        particle_speed = speed
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    shape_cfg = newton.ModelBuilder.ShapeConfig(density=0.0, kd=contact_kd, mu=0.0)
    body = builder.add_body(mass=1.0e3, inertia=wp.mat33(np.eye(3) * 1.0e3))
    builder.add_shape_box(body=body, hx=0.5, hy=0.5, hz=0.1, cfg=shape_cfg)
    builder.body_qd[body] = (0.0, 0.0, speed, 0.0, 0.0, 0.0)
    builder.add_particle(pos=(0.0, 0.0, 0.1 + radius - depth), vel=(0.0, 0.0, particle_speed), mass=1.0, radius=radius)
    builder.color()
    model = builder.finalize(device="cpu")
    model.soft_contact_kd = contact_kd
    model.soft_contact_mu = 0.0

    harvested = []

    class _RecordingVBD(SolverVBD):
        def coupling_harvest_proxy_wrenches(self, body_local_to_proxy_global, out_body_f, **kwargs):
            super().coupling_harvest_proxy_wrenches(body_local_to_proxy_global, out_body_f, **kwargs)
            harvested.append(out_body_f.numpy()[0, :3].copy())

        def coupling_harvest_proxy_particle_forces(self, particle_local_to_proxy_global, out_particle_f, **kwargs):
            super().coupling_harvest_proxy_particle_forces(particle_local_to_proxy_global, out_particle_f, **kwargs)
            harvested.append(out_particle_f.numpy()[0].copy())

    proxy_bodies = [body] if proxy == "body" else []
    proxy_particles = [0] if proxy == "particle" else []
    coupled = SolverCoupledProxy(
        model=model,
        entries=[
            SolverCoupled.Entry(
                name="source", solver=SolverSemiImplicit, bodies=proxy_bodies, particles=proxy_particles
            ),
            SolverCoupled.Entry(
                name="vbd",
                solver=lambda view: _RecordingVBD(view, iterations=4),
                bodies=[] if proxy_bodies else [body],
                particles=[] if proxy_particles else [0],
                substeps=vbd_substeps,
            ),
        ],
        coupling=SolverCoupledProxy.Config(
            proxies=[
                SolverCoupledProxy.Proxy(
                    source="source",
                    destination="vbd",
                    bodies=proxy_bodies,
                    particles=proxy_particles,
                    collision_pipeline=lambda view: newton.CollisionPipeline(view, soft_contact_gap=0.01),
                )
            ],
        ),
    )
    coupled.step(model.state(), model.state(), None, None, dt)
    return harvested[-1]


class TestSolverVBDCouplingHooks(unittest.TestCase):
    """VBD-specific coupling hook behavior."""

    def test_proxy_wrench_harvest_preserves_reactions_after_buffer_overflow(self):
        """Preserve the complete reaction when the per-body candidate list overflows."""
        particle_count = 12
        cap = 4

        full = _harvest_wrench_on_one_proxy_body(particle_count, particle_count)
        self.assertEqual(full["soft_contact_count"], particle_count)
        self.assertEqual(full["listed"], particle_count)
        self.assertEqual(full["overflow_max"], 0, "the uncapped reference must not overflow")
        force_full = full["wrench"][:3]
        self.assertGreater(abs(force_full[2]), 0.0, "the contacts must actually push the body")

        capped = _harvest_wrench_on_one_proxy_body(cap, particle_count)
        self.assertEqual(capped["soft_contact_count"], particle_count)
        self.assertGreater(capped["overflow_max"], cap, "the small buffer must actually overflow")

        np.testing.assert_allclose(capped["wrench"], full["wrench"], rtol=1.0e-5, atol=1.0e-6)

    def test_proxy_wrench_harvest_ignores_damping_without_relative_motion(self):
        """Harvest the same proxy-body wrench with and without contact damping for a co-moving contact.

        Sub-stepping the destination entry must not turn the proxy's motion over the whole
        coupled step into a relative approach velocity against the last substep's particle motion.
        """
        for substeps in (1, 2):
            with self.subTest(substeps=substeps):
                undamped = _harvest_comoving_proxy_contact("body", substeps, contact_kd=0.0)
                damped = _harvest_comoving_proxy_contact("body", substeps, contact_kd=1.0e3)
                self.assertLess(undamped[2], 0.0, "the particle must press on the box top")
                np.testing.assert_allclose(damped, undamped, rtol=1.0e-2, atol=1.0e-3)

    def test_proxy_particle_harvest_ignores_damping_without_relative_motion(self):
        """Harvest the same proxy-particle force with and without contact damping for a co-moving contact."""
        for substeps in (1, 2):
            with self.subTest(substeps=substeps):
                undamped = _harvest_comoving_proxy_contact("particle", substeps, contact_kd=0.0)
                damped = _harvest_comoving_proxy_contact("particle", substeps, contact_kd=1.0e3)
                self.assertGreater(undamped[2], 0.0, "the box top must push the particle up")
                np.testing.assert_allclose(damped, undamped, rtol=1.0e-2, atol=1.0e-3)

    def test_proxy_particle_harvest_reads_solved_pose_with_substeps(self):
        """Harvest the proxy-particle force at the solved pose of a sub-stepped destination entry.

        The box moves up into a resting particle, so the contact force grows over the step. A
        sub-stepped entry steps its own scratch states, and the harvest reads the solved pose from
        ``state_out``; the result then stays close to the single-substep harvest.
        """
        for contact_kd in (0.0, 1.0e3):
            with self.subTest(contact_kd=contact_kd):
                single = _harvest_comoving_proxy_contact("particle", 1, contact_kd=contact_kd, particle_speed=0.0)
                substepped = _harvest_comoving_proxy_contact("particle", 2, contact_kd=contact_kd, particle_speed=0.0)
                self.assertGreater(single[2], 0.0, "the box top must push the particle up")
                np.testing.assert_allclose(substepped, single, rtol=0.15, atol=1.0e-3)

    def test_external_rigid_solver_harvests_particle_soft_contacts(self):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.add_shape_sphere(body=body, radius=0.1)
        builder.add_particle(pos=(0.15, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.1)
        builder.color()
        model = builder.finalize(device="cpu")
        solver = SolverVBD(model=model, iterations=1, integrate_with_external_rigid_solver=True)

        state_in = model.state()
        state_out = model.state()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()
        collision_pipeline.collide(state_in, contacts)
        self.assertGreater(int(contacts.soft_contact_count.numpy()[0]), 0)
        solver.step(state_in, state_out, control=None, contacts=contacts, dt=1.0 / 60.0)

        out_particle_f = wp.zeros(model.particle_count, dtype=wp.vec3, device=model.device)
        solver.coupling_harvest_proxy_particle_forces(
            wp.array([0], dtype=int, device=model.device),
            out_particle_f,
            particle_qd_before=state_in.particle_qd,
            state=state_in,
            state_out=state_out,
            contacts=contacts,
            dt=1.0 / 60.0,
        )
        self.assertTrue(np.all(np.isfinite(out_particle_f.numpy())))


class TestSolverCoupledProxyJoints(unittest.TestCase):
    """Proxy joints preserve source drive commands in destination solves."""

    def test_aliased_proxy_joint_copies_control_target_each_iteration(self):
        _ControlRecordingSolver.instances.clear()
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        source_body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        proxy_body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        source_joint = builder.add_joint_prismatic(parent=-1, child=source_body, axis=(1.0, 0.0, 0.0))
        proxy_joint = builder.add_joint_prismatic(parent=-1, child=proxy_body, axis=(1.0, 0.0, 0.0))
        builder.add_articulation([source_joint])
        builder.add_articulation([proxy_joint])
        model = builder.finalize(device="cpu")

        coupled = SolverCoupledProxy(
            model=model,
            entries=[
                SolverCoupled.Entry(
                    name="src",
                    solver=_ControlRecordingSolver,
                    bodies=[source_body],
                    joints=[source_joint],
                ),
                SolverCoupled.Entry(name="dst", solver=_ControlRecordingSolver, bodies=[proxy_body]),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy(
                        source="src",
                        destination="dst",
                        joints=[source_joint],
                        proxy_joints=[proxy_joint],
                    )
                ],
                iterations=3,
            ),
        )
        control = model.control()
        control.joint_target_q.assign(np.array([0.25, 0.75], dtype=np.float32))
        control.joint_target_qd.assign(np.array([0.5, 1.5], dtype=np.float32))

        coupled.step(model.state(), model.state(), control, contacts=None, dt=1.0 / 60.0)

        source_solver, destination_solver = _ControlRecordingSolver.instances
        self.assertEqual(len(source_solver.joint_target_q), 3)
        self.assertEqual(len(destination_solver.joint_target_q), 3)
        for target_q, target_qd in zip(
            destination_solver.joint_target_q,
            destination_solver.joint_target_qd,
            strict=True,
        ):
            np.testing.assert_array_equal(target_q, np.array([0.25], dtype=np.float32))
            np.testing.assert_array_equal(target_qd, np.array([0.5], dtype=np.float32))


class TestSolverCoupledMuJoCoVBDMultiEnv(unittest.TestCase):
    """Regression tests for multi-world MuJoCo/VBD solver partitions."""

    def test_compacted_articulation_end_excludes_loop_joint(self):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        base = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        root_joint = builder.add_joint_fixed(parent=-1, child=base)
        middle = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        middle_joint = builder.add_joint_revolute(parent=base, child=middle, axis=(0.0, 0.0, 1.0))
        link = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        tree_joint = builder.add_joint_revolute(parent=middle, child=link, axis=(0.0, 0.0, 1.0))
        builder.add_articulation([root_joint, middle_joint, tree_joint])
        loop_joint = builder.add_joint_fixed(parent=link, child=base)
        builder.joint_articulation[loop_joint] = -1
        model = builder.finalize(device="cpu")

        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(
                    name="loop",
                    solver=SolverSemiImplicit,
                    bodies=[base, middle, link],
                    joints=[root_joint, middle_joint, tree_joint, loop_joint],
                )
            ],
        )

        view = coupled.view("loop")
        np.testing.assert_array_equal(view.articulation_start.numpy(), [0, 4])
        np.testing.assert_array_equal(view.articulation_end.numpy(), [3])

    def test_compacted_multi_world_articulation_end_is_rebased(self):
        """articulation_end must be rebased to local joint ids, matching articulation_start.

        Regression: compaction rebased articulation_start but left articulation_end as
        global joint indices, so a non-first-world articulation got an out-of-bounds
        end (e.g. end=9 in an 8-joint view), corrupting solver FK (fixed base displaced).
        """
        world_count = 2
        template = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))

        # Articulation A: fixed base + one revolute link (the "rigid" entry).
        base = template.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), label="base")
        jf = template.add_joint_fixed(parent=-1, child=base)
        link = template.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), label="link")
        jr = template.add_joint_revolute(parent=base, child=link, axis=(0.0, 0.0, 1.0))
        template.add_articulation([jf, jr])
        # Articulation B: a free body owned by the other entry.
        free_body = template.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), label="free")
        jfree = template.add_joint_free(child=free_body)
        template.add_articulation([jfree])

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.replicate(template, copy_count=world_count)
        builder.color()
        model = builder.finalize(device="cpu")

        bpw, jpw = template.body_count, template.joint_count

        def expand(ids, stride):
            return [w * stride + i for w in range(world_count) for i in ids]

        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(
                    name="rigid",
                    solver=SolverSemiImplicit,
                    bodies=expand([base, link], bpw),
                    joints=expand([jf, jr], jpw),
                ),
                SolverCoupled.Entry(
                    name="free",
                    solver=SolverSemiImplicit,
                    bodies=expand([free_body], bpw),
                    joints=expand([jfree], jpw),
                ),
            ],
        )

        view = coupled.view("rigid")
        starts = view.articulation_start.numpy()
        ends = view.articulation_end.numpy()
        # Two articulations (one per world), each spanning 2 joints in the 4-joint view.
        self.assertEqual(starts.tolist(), [0, 2, 4])
        self.assertEqual(ends.tolist(), [2, 4])
        # End indices must stay within the compacted joint range (no OOB).
        self.assertTrue(all(e <= view.joint_count for e in ends))


def _assert_single_root_articulations(test, view):
    """Check that every view articulation is a contiguous tree headed by its only root joint."""
    starts = view.articulation_start.numpy()
    ends = view.articulation_end.numpy()
    parents = view.joint_parent.numpy()
    children = view.joint_child.numpy()
    articulation = view.joint_articulation.numpy()
    np.testing.assert_array_equal(ends, starts[1:])
    for row, (start, end) in enumerate(zip(starts[:-1], ends, strict=True)):
        np.testing.assert_array_equal(articulation[start:end], row)
        test.assertEqual(parents[start], -1)
        test.assertTrue(all(parents[joint] in children[start:joint] for joint in range(start + 1, end)))
    # Reduced-coordinate solvers expect articulated bodies in joint order.
    np.testing.assert_array_equal(children, np.arange(view.joint_count))


def _step_coupled(model, coupled, steps=10):
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    for _ in range(steps):
        coupled.step(state_0, state_1, control, None, 1.0 / 120.0)
        state_0, state_1 = state_1, state_0
    return state_0.body_q.numpy()


def _assert_proxy_reset_buffers(test, model, coupled, mapping, entity_world):
    """Check masked and full reset behavior for one two-world proxy mapping."""
    proxy_ids_global = mapping.proxy_ids_global.numpy()
    proxy_worlds = entity_world.numpy()[proxy_ids_global]
    np.testing.assert_array_equal(proxy_worlds, [0, 1])

    coupling_forces_shape = mapping.coupling_forces.numpy().shape
    coupling_forces = np.arange(1, 1 + np.prod(coupling_forces_shape), dtype=np.float32).reshape(coupling_forces_shape)
    coupling_forces_previous_shape = mapping.coupling_forces_previous.numpy().shape
    coupling_forces_previous = np.arange(
        101,
        101 + np.prod(coupling_forces_previous_shape),
        dtype=np.float32,
    ).reshape(coupling_forces_previous_shape)
    aitken_residual_previous_shape = mapping.aitken_residual_previous.numpy().shape
    aitken_residual_previous = np.arange(
        201,
        201 + np.prod(aitken_residual_previous_shape),
        dtype=np.float32,
    ).reshape(aitken_residual_previous_shape)
    proxy_qd_before_shape = mapping.proxy_qd_before.numpy().shape
    proxy_qd_before = np.arange(301, 301 + np.prod(proxy_qd_before_shape), dtype=np.float32).reshape(
        proxy_qd_before_shape
    )
    aitken_stats = np.array([17.0, 19.0], dtype=np.float32)
    aitken_relaxation = np.array([0.375], dtype=np.float32)
    aitken_has_previous = np.array([1], dtype=np.int32)

    mapping.coupling_forces.assign(coupling_forces)
    mapping.coupling_forces_previous.assign(coupling_forces_previous)
    mapping.aitken_residual_previous.assign(aitken_residual_previous)
    mapping.proxy_qd_before.assign(proxy_qd_before)
    mapping.aitken_stats.assign(aitken_stats)
    mapping.aitken_relaxation.assign(aitken_relaxation)
    mapping.aitken_has_previous.assign(aitken_has_previous)

    coupled.reset(
        model.state(),
        world_mask=wp.array((False, False, False), dtype=wp.bool, device=model.device),
        flags=0,
    )
    for array, expected in (
        (mapping.coupling_forces, coupling_forces),
        (mapping.coupling_forces_previous, coupling_forces_previous),
        (mapping.aitken_residual_previous, aitken_residual_previous),
        (mapping.proxy_qd_before, proxy_qd_before),
        (mapping.aitken_stats, aitken_stats),
        (mapping.aitken_relaxation, aitken_relaxation),
        (mapping.aitken_has_previous, aitken_has_previous),
    ):
        np.testing.assert_array_equal(array.numpy(), expected)

    coupled.reset(
        model.state(),
        world_mask=wp.array((True, False, False), dtype=wp.bool, device=model.device),
        flags=0,
    )

    selected_rows = proxy_worlds == 0
    expected_forces = coupling_forces.copy()
    expected_forces[proxy_ids_global[selected_rows]] = 0.0
    expected_forces_previous = coupling_forces_previous.copy()
    expected_forces_previous[selected_rows] = 0.0
    expected_residual_previous = aitken_residual_previous.copy()
    expected_residual_previous[selected_rows] = 0.0
    expected_qd_before = proxy_qd_before.copy()
    expected_qd_before[mapping.proxy_ids_local.numpy()[selected_rows]] = 0.0

    np.testing.assert_array_equal(mapping.coupling_forces.numpy(), expected_forces)
    np.testing.assert_array_equal(mapping.coupling_forces_previous.numpy(), expected_forces_previous)
    np.testing.assert_array_equal(mapping.aitken_residual_previous.numpy(), expected_residual_previous)
    np.testing.assert_array_equal(mapping.proxy_qd_before.numpy(), expected_qd_before)
    np.testing.assert_array_equal(mapping.aitken_stats.numpy(), aitken_stats)
    np.testing.assert_array_equal(mapping.aitken_relaxation.numpy(), aitken_relaxation)
    np.testing.assert_array_equal(mapping.aitken_has_previous.numpy(), aitken_has_previous)

    coupled.reset(model.state(), flags=0)

    np.testing.assert_array_equal(mapping.coupling_forces.numpy(), 0.0)
    np.testing.assert_array_equal(mapping.coupling_forces_previous.numpy(), 0.0)
    np.testing.assert_array_equal(mapping.aitken_residual_previous.numpy(), 0.0)
    np.testing.assert_array_equal(mapping.proxy_qd_before.numpy(), 0.0)
    np.testing.assert_array_equal(mapping.aitken_stats.numpy(), 0.0)
    np.testing.assert_array_equal(mapping.aitken_relaxation.numpy(), [mapping.proxy_relaxation])
    np.testing.assert_array_equal(mapping.aitken_has_previous.numpy(), 0)


class TestSolverCoupledBodyProxyInertia(unittest.TestCase):
    """Body proxy mappings install full proxy inertia tensors."""

    @staticmethod
    def _entry_body_local(coupled: SolverCoupledProxy, entry_name: str, body_id: int) -> int:
        return int(coupled._entries[entry_name].body_global_to_local.numpy()[body_id])

    def test_masked_reset_preserves_other_world_proxy_history(self):
        """Verify masked reset preserves other world proxy history."""
        world_builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        source_body = world_builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        proxy_body = world_builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        world_builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_world(world_builder)
        builder.add_world(world_builder)
        model = builder.finalize(device="cpu")
        body_starts = model.body_world_start.numpy()
        source_bodies = [int(body_starts[world] + source_body) for world in range(2)]
        proxy_bodies = [int(body_starts[world] + proxy_body) for world in range(2)]

        coupled = SolverCoupledProxy(
            model=model,
            entries=[
                SolverCoupled.Entry(name="src", solver=_StepCountingCopySolver, bodies=source_bodies),
                SolverCoupled.Entry(name="dst", solver=_StepCountingCopySolver),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy(
                        source="src",
                        destination="dst",
                        bodies=source_bodies,
                        proxy_bodies=proxy_bodies,
                        proxy_relaxation=0.5,
                        proxy_relaxation_mode="aitken",
                    )
                ]
            ),
        )

        mapping = coupled._proxy_mappings[0]
        _assert_proxy_reset_buffers(self, model, coupled, mapping, model.body_world)

    def test_effective_mass_refresh_follows_source_flags(self):
        """Evaluate proxy effective masses again only after a notification that an entry names."""
        flags = newton.ModelFlags
        default_refreshing = {
            flags.BODY_INERTIAL_PROPERTIES,
            flags.BODY_PROPERTIES,
            flags.JOINT_DOF_PROPERTIES,
            flags.JOINT_DOF_INERTIAL_PROPERTIES,
            flags.JOINT_REFERENCE_POSE_PROPERTIES,
        }
        for source, refreshing in (
            (_EffectiveMassCountingSolver, default_refreshing),
            # The destination keeps the default flags, and the coupler refreshes on the union.
            (_JointEffectiveMassCountingSolver, default_refreshing | {flags.JOINT_PROPERTIES}),
        ):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
            model = builder.finalize(device="cpu")
            coupled = SolverCoupledProxy(
                model=model,
                entries=[
                    SolverCoupled.Entry(name="src", solver=source, bodies=[body]),
                    SolverCoupled.Entry(name="dst", solver=_StepCountingCopySolver),
                ],
                coupling=SolverCoupledProxy.Config(
                    proxies=[SolverCoupledProxy.Proxy(source="src", destination="dst", bodies=[body])]
                ),
            )
            solver = _StepCountingCopySolver.instances["src"]
            for flag in (
                flags.JOINT_PROPERTIES,
                flags.JOINT_DOF_PROPERTIES,
                flags.JOINT_DOF_INERTIAL_PROPERTIES,
                flags.JOINT_REFERENCE_POSE_PROPERTIES,
                flags.BODY_PROPERTIES,
                flags.BODY_INERTIAL_PROPERTIES,
                flags.SHAPE_PROPERTIES,
            ):
                before = solver.effective_mass_evals
                coupled.notify_model_changed(flag)
                expected = 1 if flag in refreshing else 0
                self.assertEqual(solver.effective_mass_evals - before, expected, msg=f"{source.__name__} {flag!r}")

    def test_body_proxy_aitken_relaxation_converges_affine_fixed_point(self):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        model = builder.finalize(device="cpu")

        coupled = SolverCoupledProxy(
            model=model,
            entries=[
                SolverCoupled.Entry(name="src", solver=_AffineBodyForceSourceSolver, bodies=[body]),
                SolverCoupled.Entry(name="dst", solver=_AffineProxyBodyFeedbackSolver),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy(
                        source="src",
                        destination="dst",
                        bodies=[body],
                        proxy_relaxation_mode="aitken",
                        proxy_relaxation=1.0,
                        proxy_relaxation_min=0.1,
                        proxy_relaxation_max=1.0,
                    )
                ],
                iterations=3,
            ),
        )

        coupled.step(model.state(), model.state(), control=None, contacts=None, dt=1.0)

        mapping = coupled._proxy_mappings[0]
        np.testing.assert_allclose(mapping.coupling_forces.numpy()[body, 0], 1.0 / 3.0, atol=1.0e-6)
        np.testing.assert_allclose(mapping.aitken_relaxation.numpy()[0], 1.0 / 3.0, atol=1.0e-6)

    def test_duplicate_body_proxy_mapping_ids_are_rejected(self):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        for _ in range(3):
            builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        model = builder.finalize(device="cpu")

        with self.assertRaisesRegex(ValueError, "Duplicate source body"):
            SolverCoupledProxy(
                model=model,
                entries=[
                    SolverCoupled.Entry(name="src", solver=_StepCountingCopySolver, bodies=[0, 1]),
                    SolverCoupled.Entry(name="dst", solver=_StepCountingCopySolver),
                ],
                coupling=SolverCoupledProxy.Config(
                    proxies=[
                        SolverCoupledProxy.Proxy(
                            source="src",
                            destination="dst",
                            bodies=[0, 0],
                            proxy_bodies=[1, 2],
                        ),
                    ],
                ),
            )

        with self.assertRaisesRegex(ValueError, "Duplicate proxy body"):
            SolverCoupledProxy(
                model=model,
                entries=[
                    SolverCoupled.Entry(name="src", solver=_StepCountingCopySolver, bodies=[0, 1]),
                    SolverCoupled.Entry(name="dst", solver=_StepCountingCopySolver),
                ],
                coupling=SolverCoupledProxy.Config(
                    proxies=[
                        SolverCoupledProxy.Proxy(
                            source="src",
                            destination="dst",
                            bodies=[0, 1],
                            proxy_bodies=[2, 2],
                        ),
                    ],
                ),
            )

    def test_cross_world_body_proxy_mapping_is_rejected(self):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.begin_world()
        source_body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.end_world()
        builder.begin_world()
        proxy_body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.end_world()
        model = builder.finalize(device="cpu")

        with self.assertRaisesRegex(ValueError, "same world"):
            SolverCoupledProxy(
                model=model,
                entries=[
                    SolverCoupled.Entry(name="src", solver=_StepCountingCopySolver, bodies=[source_body]),
                    SolverCoupled.Entry(name="dst", solver=_StepCountingCopySolver, bodies=[proxy_body]),
                ],
                coupling=SolverCoupledProxy.Config(
                    proxies=[
                        SolverCoupledProxy.Proxy(
                            source="src",
                            destination="dst",
                            bodies=[source_body],
                            proxy_bodies=[proxy_body],
                        ),
                    ],
                ),
            )

    def test_body_proxy_maps_proxy_indexed_feedback_to_source(self):
        _BodyForceRecordingSolver.instances.clear()
        _ProxyBodyHookSolver.instances.clear()

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        model = builder.finalize(device="cpu")

        coupled = SolverCoupledProxy(
            model=model,
            entries=[
                SolverCoupled.Entry(name="src", solver=_BodyForceRecordingSolver, bodies=[0]),
                SolverCoupled.Entry(name="dst", solver=_ProxyBodyHookSolver, bodies=[1]),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy(
                        source="src",
                        destination="dst",
                        bodies=[0],
                        proxy_bodies=[2],
                    ),
                ],
            ),
        )

        state_0 = model.state()
        state_1 = model.state()
        dt = 0.5

        coupled.step(state_0, state_1, control=None, contacts=None, dt=dt)
        coupled.step(state_1, state_0, control=None, contacts=None, dt=dt)

        src_solver = _BodyForceRecordingSolver.instances[-1]
        expected = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        self.assertEqual(src_solver.input_body_f[1].shape[0], 1)
        np.testing.assert_allclose(src_solver.input_body_f[1][0], expected, atol=1.0e-6)

    def test_body_proxy_feedback_relaxation_blends_next_step_force_input(self):
        _BodyForceRecordingSolver.instances.clear()
        _ProxyBodyHookSolver.instances.clear()

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        model = builder.finalize(device="cpu")

        coupled = SolverCoupledProxy(
            model=model,
            entries=[
                SolverCoupled.Entry(name="src", solver=_BodyForceRecordingSolver, bodies=[0]),
                SolverCoupled.Entry(name="dst", solver=_ProxyBodyHookSolver, bodies=[1]),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy(
                        source="src",
                        destination="dst",
                        bodies=[0],
                        proxy_bodies=[2],
                        proxy_relaxation=0.25,
                    ),
                ],
            ),
        )

        state_0 = model.state()
        state_1 = model.state()
        dt = 0.5

        coupled.step(state_0, state_1, control=None, contacts=None, dt=dt)
        coupled.step(state_1, state_0, control=None, contacts=None, dt=dt)

        src_solver = _BodyForceRecordingSolver.instances[-1]
        expected = 0.25 * np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        np.testing.assert_allclose(src_solver.input_body_f[1][0], expected, atol=1.0e-6)


def test_particle_proxy_impact(test, device):
    """Apply a head-on impact to both endpoints in the same step with one destination solve."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    particle = builder.add_particle((-0.125, 0.0, 0.0), (1.0, 0.0, 0.0), mass=1.0, radius=0.02)
    body = builder.add_body()
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    model = builder.finalize(device=device)
    mass = float(model.body_mass.numpy()[body])
    for source, local in ((SolverSemiImplicit, True), (SolverSemiImplicit, False), (SolverXPBD, True)):
        with test.subTest(source=source.__name__, local=local):
            proxy = SolverCoupledProxy.Proxy(
                source="particle",
                destination="box",
                particles=[particle],
                collision_pipeline=newton.CollisionPipeline if local else None,
            )
            coupled = SolverCoupledProxy(
                model,
                entries=[
                    SolverCoupled.Entry("particle", source, particles=[particle]),
                    SolverCoupled.Entry("box", SolverXPBD, bodies=[body], joints=[0]),
                ],
                coupling=SolverCoupledProxy.Config(proxies=[proxy], correct_source=True),
            )
            pipeline = None if local else newton.CollisionPipeline(model)
            contacts = None if local else pipeline.contacts()
            state, output, control = model.state(), model.state(), model.control()
            for step in range(10):
                state.clear_forces()
                if pipeline is not None:
                    pipeline.collide(state, contacts)
                coupled.step(state, output, control, contacts, 0.001)
                state, output = output, state
                u = float(state.particle_qd.numpy()[particle, 0])
                v = float(state.body_qd.numpy()[body, 0])
                test.assertAlmostEqual(u + mass * v, 1.0, delta=1.0e-4)
                test.assertLessEqual(0.5 * (u * u + mass * v * v), 0.5001)
                if step < 5:
                    test.assertAlmostEqual(v, 0.0, delta=1.0e-4)
            test.assertGreater(v, 0.05)
            test.assertGreater(v, u)
            test.assertGreater(float(state.body_q.numpy()[body, 0] - state.particle_q.numpy()[particle, 0]), 0.12)


class TestSolverCoupledParticleProxy(unittest.TestCase):
    """Particle proxy mappings keep proxy particles dynamic in the destination view."""

    def setUp(self):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_particle(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=2.0, radius=0.0)
        builder.add_particle(pos=(1.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=2.0, radius=0.0)
        self.model = builder.finalize(device="cpu")

    def _make_coupled(self, dst_solver=_ProxyParticleKickSolver):
        return SolverCoupledProxy(
            model=self.model,
            entries=[
                SolverCoupled.Entry(name="src", solver=_ParticleForceRecordingSolver, particles=[0]),
                SolverCoupled.Entry(name="dst", solver=dst_solver, particles=[1]),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy(
                        source="src",
                        destination="dst",
                        particles=[0],
                        mass_scale=0.5,
                    ),
                ],
            ),
        )

    def test_masked_reset_preserves_other_world_proxy_history(self):
        """Verify masked reset preserves other world proxy history."""
        world_builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        source_particle = world_builder.add_particle(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.0)
        proxy_particle = world_builder.add_particle(pos=(1.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.0)
        world_builder.add_particle(pos=(2.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.0)

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_world(world_builder)
        builder.add_world(world_builder)
        model = builder.finalize(device="cpu")
        particle_starts = model.particle_world_start.numpy()
        source_particles = [int(particle_starts[world] + source_particle) for world in range(2)]
        proxy_particles = [int(particle_starts[world] + proxy_particle) for world in range(2)]

        coupled = SolverCoupledProxy(
            model=model,
            entries=[
                SolverCoupled.Entry(name="src", solver=_StepCountingCopySolver, particles=source_particles),
                SolverCoupled.Entry(name="dst", solver=_StepCountingCopySolver),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy(
                        source="src",
                        destination="dst",
                        particles=source_particles,
                        proxy_particles=proxy_particles,
                        proxy_relaxation=0.5,
                        proxy_relaxation_mode="aitken",
                    )
                ]
            ),
        )

        mapping = coupled._proxy_particle_mappings[0]
        _assert_proxy_reset_buffers(self, model, coupled, mapping, model.particle_world)

    def test_global_mask_resets_global_proxy_history(self):
        """Reset global proxy history through the final world-mask entry."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        source_particle = builder.add_particle(
            pos=(-1.0, 0.0, 0.0),
            vel=(0.0, 0.0, 0.0),
            mass=1.0,
            radius=0.0,
        )
        builder.begin_world()
        builder.add_particle(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.0)
        builder.end_world()
        proxy_particle = builder.add_particle(
            pos=(1.0, 0.0, 0.0),
            vel=(0.0, 0.0, 0.0),
            mass=1.0,
            radius=0.0,
        )
        model = builder.finalize(device="cpu")

        np.testing.assert_array_equal(model.particle_world.numpy(), (-1, 0, -1))
        np.testing.assert_array_equal(model.particle_world_start.numpy(), (1, 2, 3))

        coupled = SolverCoupledProxy(
            model=model,
            entries=[
                SolverCoupled.Entry(name="src", solver=_StepCountingCopySolver, particles=[source_particle]),
                SolverCoupled.Entry(name="dst", solver=_StepCountingCopySolver),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy(
                        source="src",
                        destination="dst",
                        particles=[source_particle],
                        proxy_particles=[proxy_particle],
                        proxy_relaxation=0.5,
                        proxy_relaxation_mode="aitken",
                    )
                ]
            ),
        )
        mapping = coupled._proxy_particle_mappings[0]
        for values in (
            mapping.coupling_forces,
            mapping.coupling_forces_previous,
            mapping.aitken_residual_previous,
            mapping.proxy_qd_before,
        ):
            values.fill_(1.0)

        coupled.reset(
            model.state(),
            world_mask=wp.array((False, True), dtype=wp.bool, device=model.device),
            flags=0,
        )

        coupling_forces = np.ones_like(mapping.coupling_forces.numpy())
        coupling_forces[mapping.proxy_ids_global.numpy()] = 0.0
        np.testing.assert_array_equal(mapping.coupling_forces.numpy(), coupling_forces)
        np.testing.assert_array_equal(mapping.coupling_forces_previous.numpy(), 0.0)
        np.testing.assert_array_equal(mapping.aitken_residual_previous.numpy(), 0.0)

        proxy_qd_before = np.ones_like(mapping.proxy_qd_before.numpy())
        proxy_qd_before[mapping.proxy_ids_local.numpy()] = 0.0
        np.testing.assert_array_equal(mapping.proxy_qd_before.numpy(), proxy_qd_before)

    def test_cross_world_particle_proxy_mapping_is_rejected(self):
        """Verify cross world particle proxy mapping is rejected."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.begin_world()
        source_particle = builder.add_particle(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.0)
        builder.end_world()
        builder.begin_world()
        proxy_particle = builder.add_particle(pos=(1.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.0)
        builder.end_world()
        model = builder.finalize(device="cpu")

        with self.assertRaisesRegex(ValueError, "same world"):
            SolverCoupledProxy(
                model=model,
                entries=[
                    SolverCoupled.Entry(
                        name="src",
                        solver=_StepCountingCopySolver,
                        particles=[source_particle],
                    ),
                    SolverCoupled.Entry(
                        name="dst",
                        solver=_StepCountingCopySolver,
                        particles=[proxy_particle],
                    ),
                ],
                coupling=SolverCoupledProxy.Config(
                    proxies=[
                        SolverCoupledProxy.Proxy(
                            source="src",
                            destination="dst",
                            particles=[source_particle],
                            proxy_particles=[proxy_particle],
                        )
                    ]
                ),
            )

    def test_duplicate_particle_proxy_mapping_ids_are_rejected(self):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        for i in range(3):
            builder.add_particle(pos=(float(i), 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.0)
        model = builder.finalize(device="cpu")

        with self.assertRaisesRegex(ValueError, "Duplicate source particle"):
            SolverCoupledProxy(
                model=model,
                entries=[
                    SolverCoupled.Entry(name="src", solver=_ParticleForceRecordingSolver, particles=[0, 1]),
                    SolverCoupled.Entry(name="dst", solver=_ProxyParticleKickSolver, particles=[2]),
                ],
                coupling=SolverCoupledProxy.Config(
                    proxies=[
                        SolverCoupledProxy.Proxy(
                            source="src",
                            destination="dst",
                            particles=[0, 0],
                            proxy_particles=[1, 2],
                        ),
                    ],
                ),
            )

        with self.assertRaisesRegex(ValueError, "Duplicate proxy particle"):
            SolverCoupledProxy(
                model=model,
                entries=[
                    SolverCoupled.Entry(name="src", solver=_ParticleForceRecordingSolver, particles=[0, 1]),
                    SolverCoupled.Entry(name="dst", solver=_ProxyParticleKickSolver, particles=[2]),
                ],
                coupling=SolverCoupledProxy.Config(
                    proxies=[
                        SolverCoupledProxy.Proxy(
                            source="src",
                            destination="dst",
                            particles=[0, 1],
                            proxy_particles=[2, 2],
                        ),
                    ],
                ),
            )

    def test_proxy_destination_view_keeps_and_scales_particle_mass(self):
        _ParticleForceRecordingSolver.instances.clear()
        coupled = self._make_coupled()

        src_view = coupled.view("src")
        dst_view = coupled.view("dst")

        self.assertEqual(src_view.particle_inv_mass.shape[0], 2)
        self.assertEqual(src_view.particle_inv_mass.numpy()[1], 0.0)
        np.testing.assert_allclose(dst_view.particle_mass.numpy(), [1.0, 2.0])
        np.testing.assert_allclose(dst_view.particle_inv_mass.numpy(), [1.0, 0.5])
        np.testing.assert_allclose(self.model.particle_mass.numpy(), [2.0, 2.0])

    def test_particle_properties_keep_view_particle_masses(self):
        """Particle property updates keep scaled proxy masses and zero masses of particles another entry owns."""
        _ParticleForceRecordingSolver.instances.clear()
        coupled = self._make_coupled()
        src_view = coupled.view("src")
        dst_view = coupled.view("dst")

        self.model.particle_mass.assign([4.0, 2.0])
        self.model.particle_inv_mass.assign([0.25, 0.5])
        coupled.notify_model_changed(newton.ModelFlags.PARTICLE_PROPERTIES)

        np.testing.assert_allclose(src_view.particle_mass.numpy(), [4.0, 0.0])
        np.testing.assert_allclose(src_view.particle_inv_mass.numpy(), [0.25, 0.0])
        np.testing.assert_allclose(dst_view.particle_mass.numpy(), [2.0, 2.0])
        np.testing.assert_allclose(dst_view.particle_inv_mass.numpy(), [0.5, 0.5])

    def test_correct_source_uses_final_relaxed_force(self):
        """Restore the original input and apply external and relaxed forces once."""
        proxy = SolverCoupledProxy.Proxy(source="src", destination="dst", particles=[0], proxy_relaxation=0.5)
        coupled = SolverCoupledProxy(
            model=self.model,
            entries=[
                SolverCoupled.Entry("src", SolverSemiImplicit, particles=[0], substeps=2),
                SolverCoupled.Entry("dst", _ZeroingProxyParticleHookSolver, particles=[1]),
            ],
            coupling=SolverCoupledProxy.Config(proxies=[proxy], iterations=2, correct_source=True),
        )
        state, output = self.model.state(), self.model.state()
        state.particle_f.assign([[4.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        coupled.step(state, output, None, None, dt=0.5)
        # Two relaxed updates towards 7 N yield 3.5 N, then 5.25 N.
        self.assertEqual(coupled.solver("dst").harvest_calls, 2)
        np.testing.assert_allclose(output.particle_qd.numpy()[0], [1.0, 1.3125, 0.0], atol=1.0e-6)
        np.testing.assert_array_equal(state.particle_qd.numpy()[0], np.zeros(3))

    def test_correct_source_retry_preserves_feedback(self):
        """A failed correction must not change the first predictor on retry."""
        coupled = SolverCoupledProxy(
            model=self.model,
            entries=[
                SolverCoupled.Entry("src", _ParticleForceRecordingSolver, particles=[0]),
                SolverCoupled.Entry("dst", _ZeroingProxyParticleHookSolver, particles=[1]),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[SolverCoupledProxy.Proxy("src", "dst", particles=[0], proxy_relaxation=0.5)],
                iterations=2,
                correct_source=True,
            ),
        )
        source = coupled.solver("src")
        state, output = self.model.state(), self.model.state()
        coupled.step(state, output, None, None, dt=0.5)
        # The first step committed 5.25 N. Fail after two more relaxed updates.
        step = source.step

        def fail_correction(*args, **kwargs):
            if len(source.input_particle_f) == 5:
                raise RuntimeError("source correction failed")
            step(*args, **kwargs)

        with mock.patch.object(source, "step", side_effect=fail_correction):
            with self.assertRaisesRegex(RuntimeError, "source correction failed"):
                coupled.step(state, output, None, None, dt=0.5)
        self.assertFalse(coupled.entry_output_state_valid())
        self.assertIs(coupled.entry_state("src"), coupled.entry_state("src", phase="input"))
        coupled.step(state, output, None, None, dt=0.5)
        self.assertTrue(coupled.entry_output_state_valid())
        np.testing.assert_allclose(source.input_particle_f[-3][0], [0.0, 5.25, 0.0])

    def test_correct_source_retry_preserves_collision_cadence(self):
        """Retry cached and fresh steps without advancing the collision provider twice."""
        pipeline = _FakeProxyCollisionPipeline(self.model.device)
        proxy = SolverCoupledProxy.Proxy(
            "src", "dst", particles=[0], collision_pipeline=lambda view: pipeline, collide_interval=2
        )
        coupled = SolverCoupledProxy(
            model=self.model,
            entries=[
                SolverCoupled.Entry("src", _ParticleForceRecordingSolver, particles=[0]),
                SolverCoupled.Entry("dst", _ZeroingProxyParticleHookSolver, particles=[1]),
            ],
            coupling=SolverCoupledProxy.Config(proxies=[proxy], correct_source=True),
        )
        state, output = self.model.state(), self.model.state()
        source = coupled.solver("src")
        step = source.step

        def fail_replay(*args, **kwargs):
            if len(source.input_particle_f) > before:
                raise RuntimeError("replay failed")
            step(*args, **kwargs)

        coupled.step(state, output, None, None, dt=0.5)
        for counter in (1, 2):
            before = len(source.input_particle_f)
            with mock.patch.object(source, "step", side_effect=fail_replay):
                with self.assertRaisesRegex(RuntimeError, "replay failed"):
                    coupled.step(state, output, None, None, dt=0.5)
            collision_state = coupled.get_proxy_collision_state()
            self.assertEqual(collision_state, {("src", "dst"): counter})
            self.assertEqual(pipeline.collide_calls, counter)
            coupled.restore_proxy_collision_state(collision_state)
            coupled.step(state, output, None, None, dt=0.5)
            self.assertEqual(coupled.get_proxy_collision_state(), {("src", "dst"): counter + 1})
            self.assertEqual(pipeline.collide_calls, counter)

    def test_correct_source_retry_preserves_contacts_after_masked_reset(self):
        """Keep pending detection and invalidate only the selected world's matching history."""
        world = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        world.add_particle((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), mass=1.0, radius=0.01)
        for x in (0.0, 0.19995):
            body = world.add_body(xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()))
            world.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_world(world)
        builder.add_world(world)
        model = builder.finalize(device="cpu")

        def collision_pipeline(view):
            return newton.CollisionPipeline(view, contact_matching="latest")

        coupled = SolverCoupledProxy(
            model,
            entries=[
                SolverCoupled.Entry("src", SolverSemiImplicit, particles=[0, 1]),
                SolverCoupled.Entry("dst", SolverXPBD, bodies=list(range(4)), joints=list(range(4))),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy("src", "dst", particles=[0, 1], collision_pipeline=collision_pipeline)
                ],
                correct_source=True,
            ),
        )
        state, output, control = model.state(), model.state(), model.control()
        source = coupled.solver("src")
        predict = source.step

        def fail_replay(*args, **kwargs):
            if step.call_count == 2:
                raise RuntimeError("replay failed")
            return predict(*args, **kwargs)

        with mock.patch.object(source, "step", side_effect=fail_replay) as step:
            with self.assertRaisesRegex(RuntimeError, "replay failed"):
                coupled.step(state, output, control, None, 0.001)

        contacts = coupled.get_proxy_contacts("src", "dst")
        generation = contacts.contact_generation.numpy()[0]
        self.assertGreater(contacts.rigid_contact_count.numpy()[0], 0)
        coupled.reset(state, world_mask=wp.array([True, False, False], dtype=wp.bool, device=model.device), flags=0)
        coupled.step(state, output, control, None, 0.001)
        self.assertEqual(contacts.contact_generation.numpy()[0], generation)

        coupled.step(state, output, control, None, 0.001)
        self.assertEqual(contacts.contact_generation.numpy()[0], generation + 1)
        count = contacts.rigid_contact_count.numpy()[0]
        worlds = model.shape_world.numpy()[contacts.rigid_contact_shape0.numpy()[:count]]
        matches = contacts.rigid_contact_match_index.numpy()[:count]
        self.assertTrue(np.any(worlds == 0))
        self.assertTrue(np.any(worlds == 1))
        np.testing.assert_array_equal(matches[worlds == 0], -1)
        self.assertTrue(np.all(matches[worlds == 1] >= 0))

    def test_correct_source_rejects_unsupported_mappings(self):
        """Only one direction of lagged particle feedback can be replayed."""
        proxy = SolverCoupledProxy.Proxy
        for mappings in (
            [proxy("src", "dst", particles=[0], mode="staggered")],
            [proxy("src", "dst", bodies=[0])],
            [proxy("src", "dst", particles=[0]), proxy("dst", "src", particles=[1])],
        ):
            with self.subTest(mappings=mappings), self.assertRaisesRegex(ValueError, "correct_source"):
                SolverCoupledProxy(
                    model=self.model,
                    entries=[
                        SolverCoupled.Entry("src", SolverSemiImplicit, particles=[0]),
                        SolverCoupled.Entry("dst", _ProxyParticleKickSolver, particles=[1]),
                    ],
                    coupling=SolverCoupledProxy.Config(proxies=mappings, correct_source=True),
                )

    def test_particle_proxy_feedback_is_applied_on_next_step(self):
        _ParticleForceRecordingSolver.instances.clear()
        coupled = self._make_coupled()

        state_0 = self.model.state()
        state_1 = self.model.state()
        control = self.model.control()
        dt = 0.5

        coupled.step(state_0, state_1, control=None, contacts=None, dt=dt)
        coupled.step(state_1, state_0, control=control, contacts=None, dt=dt)

        solver = _ParticleForceRecordingSolver.instances[-1]
        self.assertEqual(len(solver.input_particle_f), 2)
        np.testing.assert_allclose(solver.input_particle_f[0][0], np.zeros(3), atol=1.0e-6)
        np.testing.assert_allclose(solver.input_particle_f[1][0], np.array([0.0, 4.0, 0.0]), atol=1.0e-6)

    def test_particle_proxy_feedback_relaxation_handles_zeroing_custom_harvest(self):
        _ParticleForceRecordingSolver.instances.clear()
        _ProxyParticleHookSolver.instances.clear()

        coupled = SolverCoupledProxy(
            model=self.model,
            entries=[
                SolverCoupled.Entry(name="src", solver=_ParticleForceRecordingSolver, particles=[0]),
                SolverCoupled.Entry(name="dst", solver=_ZeroingProxyParticleHookSolver, particles=[1]),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy(
                        source="src",
                        destination="dst",
                        particles=[0],
                        mass_scale=0.5,
                        proxy_relaxation=0.25,
                    ),
                ],
            ),
        )

        state_0 = self.model.state()
        state_1 = self.model.state()
        dt = 0.5

        coupled.step(state_0, state_1, control=None, contacts=None, dt=dt)
        coupled.step(state_1, state_0, control=None, contacts=None, dt=dt)

        solver = _ParticleForceRecordingSolver.instances[-1]
        self.assertEqual(len(solver.input_particle_f), 2)
        np.testing.assert_allclose(solver.input_particle_f[0][0], np.zeros(3), atol=1.0e-6)
        np.testing.assert_allclose(solver.input_particle_f[1][0], np.array([0.0, 1.75, 0.0]), atol=1.0e-6)

    def test_particle_proxy_feedback_overrelaxation_is_applied_on_next_step(self):
        _ParticleForceRecordingSolver.instances.clear()
        _ProxyParticleHookSolver.instances.clear()

        coupled = SolverCoupledProxy(
            model=self.model,
            entries=[
                SolverCoupled.Entry(name="src", solver=_ParticleForceRecordingSolver, particles=[0]),
                SolverCoupled.Entry(name="dst", solver=_ZeroingProxyParticleHookSolver, particles=[1]),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy(
                        source="src",
                        destination="dst",
                        particles=[0],
                        mass_scale=0.5,
                        proxy_relaxation=1.5,
                    ),
                ],
            ),
        )

        state_0 = self.model.state()
        state_1 = self.model.state()
        dt = 0.5

        coupled.step(state_0, state_1, control=None, contacts=None, dt=dt)
        coupled.step(state_1, state_0, control=None, contacts=None, dt=dt)

        solver = _ParticleForceRecordingSolver.instances[-1]
        self.assertEqual(len(solver.input_particle_f), 2)
        np.testing.assert_allclose(solver.input_particle_f[0][0], np.zeros(3), atol=1.0e-6)
        np.testing.assert_allclose(solver.input_particle_f[1][0], np.array([0.0, 10.5, 0.0]), atol=1.0e-6)

    def test_particle_proxy_aitken_relaxation_kernels(self):
        coupled = SolverCoupledProxy(
            model=self.model,
            entries=[
                SolverCoupled.Entry(name="src", solver=_ParticleForceRecordingSolver, particles=[0]),
                SolverCoupled.Entry(name="dst", solver=_ProxyParticleHookSolver, particles=[1]),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy(
                        source="src",
                        destination="dst",
                        particles=[0],
                        proxy_relaxation_mode="aitken",
                    )
                ],
                iterations=2,
            ),
        )

        coupled.step(self.model.state(), self.model.state(), control=None, contacts=None, dt=0.5)

        mapping = coupled._proxy_particle_mappings[0]
        np.testing.assert_allclose(mapping.coupling_forces.numpy()[0], np.array([0.0, 7.0, 0.0]), atol=1.0e-6)
        self.assertTrue(np.isfinite(mapping.aitken_relaxation.numpy()[0]))

    def test_particle_proxy_maps_proxy_indexed_feedback_to_source(self):
        _ParticleForceRecordingSolver.instances.clear()
        _ProxyParticleHookSolver.instances.clear()

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_particle(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=2.0, radius=0.0)
        builder.add_particle(pos=(1.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=2.0, radius=0.0)
        builder.add_particle(pos=(2.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=2.0, radius=0.0)
        model = builder.finalize(device="cpu")

        coupled = SolverCoupledProxy(
            model=model,
            entries=[
                SolverCoupled.Entry(name="src", solver=_ParticleForceRecordingSolver, particles=[0]),
                SolverCoupled.Entry(name="dst", solver=_ProxyParticleHookSolver, particles=[1]),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy(
                        source="src",
                        destination="dst",
                        particles=[0],
                        proxy_particles=[2],
                    ),
                ],
            ),
        )

        state_0 = model.state()
        state_1 = model.state()
        dt = 0.5

        coupled.step(state_0, state_1, control=None, contacts=None, dt=dt)
        coupled.step(state_1, state_0, control=None, contacts=None, dt=dt)

        src_solver = _ParticleForceRecordingSolver.instances[-1]
        self.assertEqual(src_solver.input_particle_f[1].shape[0], 3)
        np.testing.assert_allclose(src_solver.input_particle_f[1][0], np.array([0.0, 7.0, 0.0]), atol=1.0e-6)
        np.testing.assert_allclose(src_solver.input_particle_f[1][2], np.zeros(3), atol=1.0e-6)

    def test_proxy_destination_view_marks_proxy_particle_flags(self):
        coupled = self._make_coupled()

        src_view = coupled.view("src")
        dst_view = coupled.view("dst")
        proxy_flag = int(newton.ParticleFlags.PROXY)

        self.assertEqual(src_view.particle_flags.numpy()[0] & proxy_flag, 0)
        self.assertNotEqual(dst_view.particle_flags.numpy()[0] & proxy_flag, 0)
        self.assertEqual(self.model.particle_flags.numpy()[0] & proxy_flag, 0)

    def test_particle_flags_notify_refreshes_view_flags_in_place(self):
        """PARTICLE_PROPERTIES re-derives view-local particle flags while keeping disabled and proxy marks."""
        coupled = self._make_coupled()
        active = int(newton.ParticleFlags.ACTIVE)
        proxy = int(newton.ParticleFlags.PROXY)
        views = {name: coupled.view(name) for name in ("src", "dst")}
        pointers = {name: view.particle_flags.ptr for name, view in views.items()}

        def view_flags(name):
            local_to_global = coupled._entries[name].particle_local_to_global.numpy()
            return dict(zip(local_to_global.tolist(), views[name].particle_flags.numpy().tolist(), strict=True))

        def check(parent_flags):
            src, dst = view_flags("src"), view_flags("dst")
            # src owns particle 0; particle 1 belongs to dst and stays disabled in the src view.
            self.assertEqual(src[0], parent_flags[0])
            self.assertEqual(src.get(1, 0) & active, 0)
            # dst owns particle 1 and keeps particle 0 as a proxy.
            self.assertEqual(dst[1], parent_flags[1])
            self.assertEqual(dst[0], parent_flags[0] | proxy)
            for name, view in views.items():
                self.assertEqual(view.particle_flags.ptr, pointers[name])

        flags = self.model.particle_flags.numpy()
        check(flags)

        flags[:] &= ~active
        self.model.particle_flags.assign(flags)
        coupled.notify_model_changed(newton.ModelFlags.PARTICLE_PROPERTIES)
        check(flags)

        flags[:] |= active
        self.model.particle_flags.assign(flags)
        coupled.notify_model_changed(newton.ModelFlags.PARTICLE_PROPERTIES)
        check(flags)

    def test_xpbd_ignores_proxy_proxy_particle_contacts(self):
        flags = int(newton.ParticleFlags.ACTIVE) | int(newton.ParticleFlags.PROXY)
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_particle(pos=(-0.02, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.05, flags=flags)
        builder.add_particle(pos=(0.02, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.05, flags=flags)
        model = builder.finalize(device="cpu")
        solver = SolverXPBD(model=model, iterations=4, soft_contact_relaxation=1.0)

        state_0 = model.state()
        state_1 = model.state()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()
        q_before = state_0.particle_q.numpy().copy()

        solver.step(state_0, state_1, control=None, contacts=contacts, dt=1.0 / 60.0)

        np.testing.assert_allclose(state_1.particle_q.numpy(), q_before, atol=1.0e-6)

    def test_xpbd_ignores_proxy_static_particle_contacts(self):
        proxy_flags = int(newton.ParticleFlags.ACTIVE) | int(newton.ParticleFlags.PROXY)
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_particle(pos=(-0.02, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.05, flags=proxy_flags)
        builder.add_particle(
            pos=(0.02, 0.0, 0.0),
            vel=(0.0, 0.0, 0.0),
            mass=0.0,
            radius=0.05,
            flags=int(newton.ParticleFlags.ACTIVE),
        )
        model = builder.finalize(device="cpu")
        solver = SolverXPBD(model=model, iterations=4, soft_contact_relaxation=1.0)

        state_0 = model.state()
        state_1 = model.state()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()
        q_before = state_0.particle_q.numpy().copy()

        solver.step(state_0, state_1, control=None, contacts=contacts, dt=1.0 / 60.0)

        np.testing.assert_allclose(state_1.particle_q.numpy(), q_before, atol=1.0e-6)

    def test_xpbd_ignores_proxy_particle_proxy_body_contacts(self):
        proxy_particle_flags = int(newton.ParticleFlags.ACTIVE) | int(newton.ParticleFlags.PROXY)
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.add_shape_sphere(body=body, radius=0.05)
        builder.add_particle(
            pos=(0.08, 0.0, 0.0),
            vel=(0.0, 0.0, 0.0),
            mass=1.0,
            radius=0.05,
            flags=proxy_particle_flags,
        )
        model = builder.finalize(device="cpu")
        view = ModelView(model, "xpbd")
        view.mark_proxy_bodies(wp.array([body], dtype=int, device=model.device))
        solver = SolverXPBD(model=view, iterations=4, soft_contact_relaxation=1.0)

        state_0 = model.state()
        state_1 = model.state()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()
        collision_pipeline.collide(state_0, contacts)
        self.assertGreater(int(contacts.soft_contact_count.numpy()[0]), 0)
        q_before = state_0.particle_q.numpy().copy()

        solver.step(state_0, state_1, control=None, contacts=contacts, dt=1.0 / 60.0)

        np.testing.assert_allclose(state_1.particle_q.numpy(), q_before, atol=1.0e-6)


add_function_test(
    TestSolverCoupledParticleProxy, "test_particle_proxy_impact", test_particle_proxy_impact, devices=get_test_devices()
)


class TestSolverCoupledVBDColoring(unittest.TestCase):
    """Compaction must remap ``body_color_groups`` for VBD entries.

    A VBD entry whose global body ids are not a 0-prefix gets compacted to dense
    local indices; the color groups must be remapped global->local, or two bodies
    joined by a joint can share a color, race in VBD's parallel solve, and the
    constraint diverges.
    """

    def test_compacted_vbd_entry_color_groups_are_valid(self):
        builder = newton.ModelBuilder()
        for _ in range(5):
            builder.add_body(mass=1.0)  # each auto-adds a free joint + articulation
        fixed_joint = builder.add_joint_fixed(parent=3, child=4)
        builder.color()
        model = builder.finalize(device="cpu")

        # "dst" owns {2,3,4} (not a 0-prefix) -> compaction maps it to local 0,1,2.
        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(
                    name="src",
                    solver=SolverSemiImplicit,
                    bodies=[0, 1],
                    joints=[0, 1],
                ),
                SolverCoupled.Entry(
                    name="dst",
                    solver=lambda view: SolverVBD(view, iterations=1),
                    bodies=[2, 3, 4],
                    joints=[2, 3, 4, fixed_joint],
                ),
            ],
        )

        view = coupled.view("dst")
        body_count = int(view.body_count)
        groups = [[int(x) for x in g.numpy()] for g in view.body_color_groups]
        parents = [int(x) for x in view.joint_parent.numpy()]
        children = [int(x) for x in view.joint_child.numpy()]

        # Color groups must partition the local body set.
        union = sorted(body for group in groups for body in group)
        self.assertEqual(union, list(range(body_count)), f"groups must partition local bodies; got {groups}")

        # No joint-connected pair may share a color.
        color_of = {body: color for color, group in enumerate(groups) for body in group}
        for parent, child in zip(parents, children, strict=True):
            if 0 <= parent < body_count and 0 <= child < body_count:
                self.assertNotEqual(
                    color_of.get(parent),
                    color_of.get(child),
                    f"joint-connected local bodies {parent},{child} share a color: {groups}",
                )

    def test_compacted_custom_namespace_does_not_mutate_parent(self):
        """Compacted entry namespaces must be view-local, not parent aliases."""
        builder = newton.ModelBuilder()
        SolverVBD.register_custom_attributes(builder)
        for _ in range(5):
            builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        joint = builder.add_joint_fixed(parent=3, child=4, custom_attributes={"vbd:dahl_eps_max": 0.1})
        builder.color()
        model = builder.finalize(device="cpu")
        model.vbd.namespace_marker = "parent metadata"

        parent_dahl_eps_max = model.vbd.dahl_eps_max.numpy().copy()
        vbd_joint_order = [2, 3, 4, joint]

        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(
                    name="src",
                    solver=SolverSemiImplicit,
                    bodies=[0, 1],
                    joints=[0, 1],
                ),
                SolverCoupled.Entry(
                    name="dst",
                    solver=lambda view: SolverVBD(view, iterations=1),
                    bodies=[2, 3, 4],
                    joints=vbd_joint_order,
                ),
            ],
        )

        np.testing.assert_array_equal(model.vbd.dahl_eps_max.numpy(), parent_dahl_eps_max)

        view = coupled.view("dst")
        self.assertIsNot(view.vbd, model.vbd)
        self.assertEqual(view.vbd.namespace_marker, model.vbd.namespace_marker)
        self.assertEqual(view.vbd.dahl_eps_max.shape[0], view.joint_count)
        np.testing.assert_array_equal(view.vbd.dahl_eps_max.numpy(), parent_dahl_eps_max[vbd_joint_order])

    @requires(*MUJOCO_MODULES)
    def test_deprecated_condim_edits_reach_compact_entries(self):
        """Apply edits of the deprecated ``mujoco:condim`` copy before the entry views are built."""
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        for i in range(4):
            body = builder.add_body(xform=wp.transform((float(i), 0.0, 1.0), wp.quat_identity()))
            builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize(device="cpu")
        with self.assertWarns(newton.NewtonDeprecationWarning):
            model.mujoco.condim.fill_(4)

        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(name="src", solver=SolverXPBD, bodies=[0, 1]),
                SolverCoupled.Entry(name="dst", solver=SolverMuJoCo, bodies=[2, 3]),
            ],
        )

        np.testing.assert_array_equal(coupled.solver("dst").mjw_model.geom_condim.numpy(), [4, 4])

    def test_compacted_custom_frequency_namespace_metadata_is_generic(self):
        builder = newton.ModelBuilder()
        for _ in range(4):
            builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        _add_equality_constraint(
            builder,
            constraint_type=newton.solvers.SolverMuJoCo.EqType.CONNECT,
            body1=0,
            body2=1,
        )
        _add_equality_constraint(
            builder,
            constraint_type=newton.solvers.SolverMuJoCo.EqType.CONNECT,
            body1=2,
            body2=3,
        )
        model = builder.finalize(device="cpu")

        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(name="src", solver=SolverSemiImplicit, bodies=[0, 1]),
                SolverCoupled.Entry(name="dst", solver=SolverSemiImplicit, bodies=[2, 3]),
            ],
        )

        view = coupled.view("dst")
        self.assertEqual(view.custom_frequency_counts["mujoco:equality_constraint"], 1)
        self.assertEqual(view.mujoco.equality_constraint_count, 1)
        self.assertEqual(view.mujoco.equality_constraint_type.shape[0], 1)
        np.testing.assert_array_equal(view.mujoco.equality_constraint_body1.numpy(), np.array([0], dtype=np.int32))
        np.testing.assert_array_equal(view.mujoco.equality_constraint_body2.numpy(), np.array([1], dtype=np.int32))
        self.assertEqual(int(view.mujoco.equality_constraint_world_start.numpy()[-1]), 1)
        self.assertNotIn("equality_constraint_count", view.overrides)
        self.assertNotIn("equality_constraint_body1", view.overrides)

    def test_compacted_world_frequency_count_matches_rows(self):
        """Compact the count and world starts of world frequencies with and without a namespace."""
        for namespace in (None, "test"):
            with self.subTest(namespace=namespace):
                prefix = f"{namespace}:" if namespace else ""
                builder = newton.ModelBuilder()
                builder.add_custom_frequency(
                    newton.ModelBuilder.CustomFrequency(
                        name="item", namespace=namespace, world_attribute=f"{prefix}item_world"
                    )
                )
                for name, references in (("item_body", "body"), ("item_world", "world")):
                    builder.add_custom_attribute(
                        newton.ModelBuilder.CustomAttribute(
                            name=name,
                            frequency=f"{prefix}item",
                            dtype=wp.int32,
                            namespace=namespace,
                            references=references,
                        )
                    )
                for body in range(2):
                    builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
                    builder.add_custom_values(**{f"{prefix}item_body": body, f"{prefix}item_world": 0})
                model = builder.finalize(device="cpu")

                coupled = SolverCoupled(
                    model=model,
                    entries=[
                        SolverCoupled.Entry(name="src", solver=SolverSemiImplicit, bodies=[0]),
                        SolverCoupled.Entry(name="dst", solver=SolverSemiImplicit, bodies=[1]),
                    ],
                )

                view = coupled.view("dst")
                target = getattr(view, namespace) if namespace else view
                self.assertEqual(view.custom_frequency_counts[f"{prefix}item"], 1)
                self.assertEqual(target.item_count, 1)
                self.assertEqual(target.item_body.shape[0], 1)
                self.assertEqual(int(target.item_world_start.numpy()[-1]), 1)
                parent = getattr(model, namespace) if namespace else model
                self.assertEqual(parent.item_count, 2)

        with self.subTest("custom array named like a count"):
            # A frequency without world metadata may coexist with a custom array named ``item_count``.
            builder = newton.ModelBuilder()
            builder.add_custom_frequency(newton.ModelBuilder.CustomFrequency(name="item"))
            builder.add_custom_attribute(
                newton.ModelBuilder.CustomAttribute(
                    name="item_body", frequency="item", dtype=wp.int32, references="body"
                )
            )
            builder.add_custom_attribute(
                newton.ModelBuilder.CustomAttribute(
                    name="item_count", frequency=newton.Model.AttributeFrequency.BODY, dtype=wp.float32
                )
            )
            for body in range(2):
                builder.add_body(
                    mass=1.0, inertia=wp.mat33(np.eye(3)), custom_attributes={"item_count": float(10 + body)}
                )
                builder.add_custom_values(item_body=body)
            model = builder.finalize(device="cpu")

            coupled = SolverCoupled(
                model=model,
                entries=[
                    SolverCoupled.Entry(name="src", solver=SolverSemiImplicit, bodies=[0]),
                    SolverCoupled.Entry(name="dst", solver=SolverSemiImplicit, bodies=[1]),
                ],
            )

            view = coupled.view("dst")
            np.testing.assert_array_equal(view.item_count.numpy(), np.array([11.0], dtype=np.float32))

    def test_compacted_world_frequency_orders_by_declared_world_attribute(self):
        """Order compacted rows by the declared world attribute, not the first world reference."""
        builder = newton.ModelBuilder()
        builder.add_custom_frequency(
            newton.ModelBuilder.CustomFrequency(name="item", namespace="test", world_attribute="test:item_world")
        )
        # Register a secondary world reference before the declared owner.
        for name, references in (("item_peer_world", "world"), ("item_body", "body"), ("item_world", "world")):
            builder.add_custom_attribute(
                newton.ModelBuilder.CustomAttribute(
                    name=name, frequency="test:item", dtype=wp.int32, namespace="test", references=references
                )
            )
        for world in range(2):
            builder.begin_world()
            for _ in range(2):
                body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
                builder.add_custom_values(
                    **{"test:item_body": body, "test:item_world": world, "test:item_peer_world": 1 - world}
                )
            builder.end_world()
        model = builder.finalize(device="cpu")

        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(name="src", solver=SolverSemiImplicit, bodies=[0, 2]),
                SolverCoupled.Entry(name="dst", solver=SolverSemiImplicit, bodies=[1, 3]),
            ],
        )

        view = coupled.view("dst")
        self.assertEqual(view.test.item_count, 2)
        np.testing.assert_array_equal(view.test.item_body.numpy(), [0, 1])
        np.testing.assert_array_equal(view.test.item_world.numpy(), [0, 1])
        np.testing.assert_array_equal(view.test.item_world_start.numpy(), [0, 1, 2, 2])

    def test_metadata_projects_nonprefix_custom_references(self):
        """Project custom-frequency metadata without claiming reset ownership."""

        builder = newton.ModelBuilder()
        for frequency in ("linkage", "entity", "link"):
            builder.add_custom_frequency(newton.ModelBuilder.CustomFrequency(name=frequency, namespace="test"))

        def add_attribute(name, frequency, dtype, *, references=None, assignment=None):
            builder.add_custom_attribute(
                newton.ModelBuilder.CustomAttribute(
                    name=name,
                    frequency=frequency,
                    dtype=dtype,
                    namespace="test",
                    references=references,
                    assignment=assignment or newton.Model.AttributeAssignment.MODEL,
                )
            )

        add_attribute("linkage_body0", "test:linkage", wp.int32, references="body")
        add_attribute("linkage_body1", "test:linkage", wp.int32, references="body")
        add_attribute("linkage_bodies", "test:linkage", wp.vec2i, references="body")
        add_attribute("linkage_world", "test:linkage", wp.int32, references="world")
        add_attribute("linkage_weight", "test:linkage", wp.float32)
        add_attribute("linkage_history", "test:linkage", wp.float32, assignment=newton.Model.AttributeAssignment.STATE)
        add_attribute("entity_body", "test:entity", wp.int32, references="body")
        add_attribute("link_entity", "test:link", wp.int32, references="test:entity")
        add_attribute(
            "state_seed",
            newton.Model.AttributeFrequency.BODY,
            wp.float32,
            assignment=newton.Model.AttributeAssignment.STATE,
        )

        for body in range(4):
            builder.add_body(
                mass=1.0,
                inertia=wp.mat33(np.eye(3)),
                custom_attributes={"test:state_seed": float(10 + body)},
            )
            builder.add_custom_values(**{"test:entity_body": body})
            builder.add_custom_values(**{"test:link_entity": body})
        builder.add_custom_values(
            **{
                "test:linkage_body0": 0,
                "test:linkage_body1": 2,
                "test:linkage_bodies": wp.vec2i(0, 2),
                "test:linkage_world": 0,
                "test:linkage_weight": 2.0,
                "test:linkage_history": 20.0,
            }
        )
        builder.add_custom_values(
            **{
                "test:linkage_body0": 1,
                "test:linkage_body1": 3,
                "test:linkage_bodies": wp.vec2i(1, 3),
                "test:linkage_world": 0,
                "test:linkage_weight": 4.0,
                "test:linkage_history": 40.0,
            }
        )
        builder.add_custom_values(
            **{
                "test:linkage_body0": -1,
                "test:linkage_body1": 1,
                "test:linkage_bodies": wp.vec2i(-1, 1),
                "test:linkage_world": 0,
                "test:linkage_weight": 6.0,
                "test:linkage_history": 60.0,
            }
        )
        model = builder.finalize(device="cpu")
        model.test.namespace_marker = "parent"

        self.assertEqual(
            model._attribute_spec("test:linkage_body0").references,
            newton.Model.AttributeFrequency.BODY,
        )
        linkage_spec = model._attribute_spec("test:linkage_bodies")
        self.assertEqual(linkage_spec.frequency, "test:linkage")
        self.assertEqual(linkage_spec.references, newton.Model.AttributeFrequency.BODY)
        self.assertEqual(model._attribute_spec("test:link_entity").references, "test:entity")
        self.assertEqual(
            model.attribute_assignment.get("test:linkage_body0", newton.Model.AttributeAssignment.MODEL),
            newton.Model.AttributeAssignment.MODEL,
        )
        self.assertIsInstance(model.attribute_specs["body_label"], newton.Model.AttributeSpec)
        for name, frequency in (
            ("body_label", newton.Model.AttributeFrequency.BODY),
            ("shape_color", newton.Model.AttributeFrequency.SHAPE),
            ("_shape_sdf_index", newton.Model.AttributeFrequency.SHAPE),
            ("tri_materials", newton.Model.AttributeFrequency.TRIANGLE),
        ):
            with self.subTest(core_attribute=name):
                self.assertEqual(model.get_attribute_frequency(name), frequency)
        self.assertEqual(
            model.get_attribute_frequency("joint_q"),
            newton.Model.AttributeFrequency.JOINT_COORD,
        )

        with self.assertLogs("newton._src.solvers.coupled.solver_coupled", level="WARNING") as logs:
            coupled = SolverCoupled(
                model=model,
                entries=[
                    SolverCoupled.Entry(name="src", solver=SolverSemiImplicit, bodies=[0, 2]),
                    SolverCoupled.Entry(name="dst", solver=SolverSemiImplicit, bodies=[1, 3]),
                ],
            )
        self.assertNotIn("test:linkage_history", coupled._reset_state_attributes)
        self.assertIn("test:state_seed", coupled._reset_state_attributes)
        self.assertIn("test:linkage_history", "\n".join(logs.output))
        view = coupled.view("dst")

        self.assertEqual(view.test.linkage_count, 2)
        self.assertEqual(view.test.entity_count, 2)
        self.assertEqual(view.test.link_count, 2)
        np.testing.assert_array_equal(view.test.linkage_body0.numpy(), [0, -1])
        np.testing.assert_array_equal(view.test.linkage_body1.numpy(), [1, 0])
        np.testing.assert_array_equal(view.test.linkage_bodies.numpy(), [[0, 1], [-1, 0]])
        np.testing.assert_array_equal(view.test.entity_body.numpy(), [0, 1])
        np.testing.assert_array_equal(view.test.link_entity.numpy(), [0, 1])
        np.testing.assert_allclose(view.test.linkage_weight.numpy(), [4.0, 6.0])

        state = view.state()
        np.testing.assert_allclose(state.test.state_seed.numpy(), [11.0, 13.0])
        np.testing.assert_allclose(state.test.linkage_history.numpy(), [40.0, 60.0])

        view.test.namespace_marker = "view"
        view.test.linkage_weight.fill_(7.0)
        self.assertEqual(model.test.namespace_marker, "parent")
        np.testing.assert_allclose(model.test.linkage_weight.numpy(), [2.0, 4.0, 6.0])

    def test_compaction_projects_late_registered_attribute(self):
        builder = newton.ModelBuilder()
        for _ in range(2):
            builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        model = builder.finalize(device="cpu")
        model.extra_values = wp.array([1.0, 2.0], dtype=wp.float32, device="cpu")
        model.attribute_frequency["extra_values"] = newton.Model.AttributeFrequency.BODY

        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(name="src", solver=SolverSemiImplicit, bodies=[0]),
                SolverCoupled.Entry(name="dst", solver=SolverSemiImplicit, bodies=[1]),
            ],
        )

        np.testing.assert_allclose(coupled.view("dst").extra_values.numpy(), [2.0])

    def test_compaction_projects_attribute_spec_registration(self):
        builder = newton.ModelBuilder()
        for _ in range(2):
            builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        model = builder.finalize(device="cpu")
        model.spec_values = wp.array([1.0, 2.0], dtype=wp.float32, device="cpu")
        model.attribute_specs["spec_values"] = newton.Model.AttributeSpec(newton.Model.AttributeFrequency.BODY)

        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(name="src", solver=SolverSemiImplicit, bodies=[0]),
                SolverCoupled.Entry(name="dst", solver=SolverSemiImplicit, bodies=[1]),
            ],
        )

        self.assertEqual(model.get_attribute_frequency("spec_values"), newton.Model.AttributeFrequency.BODY)
        np.testing.assert_allclose(coupled.view("dst").spec_values.numpy(), [2.0])

    def test_compaction_rejects_misaligned_late_registered_attribute(self):
        builder = newton.ModelBuilder()
        for _ in range(2):
            builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        model = builder.finalize(device="cpu")
        model.body_misaligned = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device="cpu")
        model.attribute_frequency["body_misaligned"] = newton.Model.AttributeFrequency.BODY

        with self.assertRaisesRegex(ValueError, "body_misaligned.*expected 2 values"):
            SolverCoupled(
                model=model,
                entries=[
                    SolverCoupled.Entry(name="src", solver=SolverSemiImplicit, bodies=[0]),
                    SolverCoupled.Entry(name="dst", solver=SolverSemiImplicit, bodies=[1]),
                ],
            )

    def test_compaction_validates_custom_reference_storage(self):
        def build_model():
            builder = newton.ModelBuilder()
            builder.add_custom_frequency(newton.ModelBuilder.CustomFrequency(name="row", namespace="test"))
            builder.add_custom_attribute(
                newton.ModelBuilder.CustomAttribute(
                    name="row_body",
                    frequency="test:row",
                    dtype=wp.int32,
                    namespace="test",
                    references="body",
                )
            )
            for body in range(2):
                builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
                builder.add_custom_values(**{"test:row_body": body})
            return builder.finalize(device="cpu")

        for value, message in (
            (None, "registered value is missing"),
            (wp.array([0], dtype=wp.int32, device="cpu"), "expected 2 rows"),
        ):
            with self.subTest(message=message):
                model = build_model()
                model.test.row_body = value
                with self.assertRaisesRegex(ValueError, message):
                    SolverCoupled(
                        model=model,
                        entries=[
                            SolverCoupled.Entry(name="src", solver=SolverSemiImplicit, bodies=[0]),
                            SolverCoupled.Entry(name="dst", solver=SolverSemiImplicit, bodies=[1]),
                        ],
                    )

    def test_metadata_projects_custom_rows_across_worlds(self):
        sub_builder = newton.ModelBuilder()
        sub_builder.add_custom_frequency(newton.ModelBuilder.CustomFrequency(name="node", namespace="test"))
        for name, references in (("node_body", "body"), ("environment", "world")):
            sub_builder.add_custom_attribute(
                newton.ModelBuilder.CustomAttribute(
                    name=name,
                    frequency="test:node",
                    dtype=wp.int32,
                    namespace="test",
                    references=references,
                )
            )
        sub_builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="node_value",
                frequency="test:node",
                dtype=wp.float32,
                namespace="test",
            )
        )
        for body in range(2):
            sub_builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
            sub_builder.add_custom_values(
                **{"test:node_body": body, "test:environment": -1, "test:node_value": float(body)}
            )

        builder = newton.ModelBuilder()
        builder.add_world(sub_builder)
        builder.add_world(sub_builder)
        model = builder.finalize(device="cpu")
        coupled = SolverCoupled(
            model=model,
            entries=[
                SolverCoupled.Entry(name="src", solver=SolverSemiImplicit, bodies=[0, 2]),
                SolverCoupled.Entry(name="dst", solver=SolverSemiImplicit, bodies=[1, 3]),
            ],
        )
        view = coupled.view("dst")

        self.assertEqual(view.test.node_count, 2)
        np.testing.assert_array_equal(view.test.node_body.numpy(), [0, 1])
        np.testing.assert_array_equal(view.test.environment.numpy(), [0, 1])
        np.testing.assert_allclose(view.test.node_value.numpy(), [1.0, 1.0])
        np.testing.assert_array_equal(view.test.environment_start.numpy(), [0, 1, 2, 2])


add_function_test(
    TestSolverVBDCouplingHooks,
    "test_reset_preserves_pose_history",
    _coupled_vbd_reset_preserves_pose_history,
    devices=get_test_devices(mode="basic"),
)


def _coupled_soft_contact_filter_preserves_unified_fields(test, device):
    """The coupled per-solver soft-contact filter must copy soft_contact_indices/barycentric, not just
    soft_contact_particle. VBD consumes the unified fields, so dropping them delivers a particle contact
    to VBD as the (-1, -1, -1) sentinel and regresses coupled VBD even with full-surface contact off
    (E7)."""
    # One particle soft contact: particle 0 on shape 0, unified record (0, -1, -1) + (1, 0, 0).
    dst_indices = wp.full(1, wp.vec3i(-1, -1, -1), dtype=wp.vec3i, device=device)
    dst_rigid_indices = wp.full(1, wp.vec3i(-1, -1, -1), dtype=wp.vec3i, device=device)
    dst_barycentric = wp.zeros(1, dtype=wp.vec3, device=device)
    wp.launch(
        _filter_soft_contacts_global_shape_ids_kernel,
        dim=1,
        inputs=[
            wp.array([1], dtype=wp.int32, device=device),  # update_filter (dirty)
            wp.array([1], dtype=wp.int32, device=device),  # src_count
            wp.array([0], dtype=wp.int32, device=device),  # src_particle
            wp.array([0], dtype=wp.int32, device=device),  # src_shape
            wp.array([wp.vec3(0.1, 0.2, 0.3)], dtype=wp.vec3, device=device),  # src_body_pos
            wp.zeros(1, dtype=wp.vec3, device=device),  # src_body_vel
            wp.array([wp.vec3(0.0, 0.0, 1.0)], dtype=wp.vec3, device=device),  # src_normal
            wp.array([7], dtype=wp.int32, device=device),  # src_tids
            wp.array([wp.vec3i(0, -1, -1)], dtype=wp.vec3i, device=device),  # src_indices
            wp.array([wp.vec3i(3, 4, 5)], dtype=wp.vec3i, device=device),  # src_rigid_indices
            wp.array([wp.vec3(1.0, 0.0, 0.0)], dtype=wp.vec3, device=device),  # src_barycentric
            None,  # mesh feature records
            wp.array([int(ShapeFlags.COLLIDE_PARTICLES)], dtype=wp.int32, device=device),  # shape_flags
            wp.array([int(ParticleFlags.ACTIVE)], dtype=wp.int32, device=device),  # particle_flags
            int(ShapeFlags.COLLIDE_PARTICLES),
            int(ParticleFlags.ACTIVE),
            wp.zeros(1, dtype=wp.int32, device=device),  # dst_count
            wp.full(1, -1, dtype=wp.int32, device=device),  # dst_particle
            wp.full(1, -1, dtype=wp.int32, device=device),  # dst_shape
            wp.zeros(1, dtype=wp.vec3, device=device),  # dst_body_pos
            wp.zeros(1, dtype=wp.vec3, device=device),  # dst_body_vel
            wp.zeros(1, dtype=wp.vec3, device=device),  # dst_normal
            wp.full(1, -1, dtype=wp.int32, device=device),  # dst_tids
            dst_indices,
            dst_rigid_indices,
            dst_barycentric,
            None,  # mesh feature records
            wp.full(1, -1, dtype=wp.int32, device=device),  # src_to_dst
        ],
        device=device,
    )
    idx = dst_indices.numpy()[0]
    test.assertEqual(
        (int(idx[0]), int(idx[1]), int(idx[2])),
        (0, -1, -1),
        "unified particle record must be copied through the filter, not left at the (-1,-1,-1) sentinel",
    )
    np.testing.assert_allclose(dst_barycentric.numpy()[0], [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(dst_rigid_indices.numpy()[0], [3, 4, 5])


add_function_test(
    TestSolverCoupledBasic,
    "test_soft_contact_filter_preserves_unified_fields",
    _coupled_soft_contact_filter_preserves_unified_fields,
    devices=get_test_devices(mode="basic"),
)


class TestSolverCoupledProxyPipelineCapacity(unittest.TestCase):
    """Keep parent contact observables independent of proxy-local collision pipelines."""

    def test_proxy_pipeline_keeps_parent_observables(self):
        """Step parent-model contact observables beside a larger proxy-local pipeline."""
        _ContactRecordingBodyHarvestSolver.instances.clear()
        builder = newton.ModelBuilder()
        ground = builder.add_ground_plane()
        src_body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.09), wp.quat_identity()))
        builder.add_shape_sphere(src_body, radius=0.1)
        dst_body = builder.add_body(xform=wp.transform(wp.vec3(1.0, 0.0, 0.09), wp.quat_identity()))
        dst_shape = builder.add_shape_sphere(dst_body, radius=0.1)
        model = builder.finalize(device="cpu")
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=16, soft_contact_max=0)
        contacts = pipeline.contacts()
        solver = SolverXPBD(model)
        observables = solver.observables({SolverBase.ObservableKind.CONTACT_F}, contacts=contacts)

        coupled = SolverCoupledProxy(
            model=model,
            entries=[
                SolverCoupled.Entry(name="src", solver=_StepCountingCopySolver, bodies=[src_body]),
                SolverCoupled.Entry(
                    name="dst",
                    solver=_ContactRecordingBodyHarvestSolver,
                    bodies=[dst_body],
                    shapes=[ground, dst_shape],
                ),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy(
                        source="src",
                        destination="dst",
                        bodies=[src_body],
                        collision_pipeline=lambda view: newton.CollisionPipeline(
                            view, rigid_contact_max=128, soft_contact_max=0
                        ),
                    ),
                ],
            ),
        )
        self.assertEqual((model.rigid_contact_max, model.soft_contact_max), (16, 0))

        state_in = model.state()
        pipeline.collide(state_in, contacts)
        coupled.step(state_in, model.state(), None, contacts, 1.0 / 60.0)
        proxy_contacts = _ContactRecordingBodyHarvestSolver.instances["dst"].step_contacts[0]
        self.assertEqual(proxy_contacts.rigid_contact_max, 128)
        solver.step(state_in, model.state(), None, contacts, 1.0 / 60.0, observables=observables)
        self.assertIs(observables.contacts, contacts)
        self.assertEqual(observables.contact_f.shape, (16,))
        count = int(contacts.rigid_contact_count.numpy()[0])
        self.assertGreater(count, 0)
        self.assertTrue(np.any(observables.contact_f.numpy()[:count, 2] != 0.0))


class _ParticleTargetRecordingCopySolver(_StepCountingCopySolver):
    """Copy solver that records the entry-local particle targets it receives."""

    def step(self, state_in, state_out, control, contacts, dt):
        target_q = control.particle_target_q
        self.particle_target_q = None if target_q is None else target_q.numpy().copy()
        super().step(state_in, state_out, control, contacts, dt)


class TestSolverCoupledKinematicParticles(unittest.TestCase):
    def _model(self):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        for i in range(3):
            builder.add_particle(pos=(float(i), 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0)
        builder.particle_flags[2] |= int(ParticleFlags.KINEMATIC)
        return builder.finalize(device="cpu")

    def test_particle_targets_are_gathered_per_entry(self):
        """Forward global particle targets to every particle-owning entry."""
        model = self._model()
        coupled = SolverCoupled(
            model,
            [
                SolverCoupled.Entry("a", _ParticleTargetRecordingCopySolver, particles=[0, 1]),
                SolverCoupled.Entry("b", _ParticleTargetRecordingCopySolver, particles=[2]),
            ],
        )
        control = model.control()
        targets = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]], dtype=np.float32)
        control.particle_target_q.assign(targets)
        coupled.step(model.state(), model.state(), control, None, 0.01)
        np.testing.assert_array_equal(coupled._entries["a"].solver.particle_target_q, targets)
        np.testing.assert_array_equal(coupled._entries["b"].solver.particle_target_q, targets)

    def test_unsupported_entry_ignores_foreign_kinematic_particles(self):
        """Build an entry without kinematic support next to an entry that owns KINEMATIC particles."""

        class _NoKinematicSolver(_StepCountingCopySolver):
            def __init__(self, model):
                super().__init__(model)
                self._raise_if_kinematic_particles()

        model = self._model()
        SolverCoupled(
            model,
            [
                SolverCoupled.Entry("a", _NoKinematicSolver, particles=[0, 1]),
                SolverCoupled.Entry("b", _StepCountingCopySolver, particles=[2]),
            ],
        )
        with self.assertRaises(NotImplementedError):
            SolverCoupled(model, [SolverCoupled.Entry("a", _NoKinematicSolver, particles=[0, 1, 2])])

    def test_substepped_entry_rejects_kinematic_particles(self):
        """Refuse substeps > 1 for an entry owning active KINEMATIC particles, since targets are not interpolated."""
        model = self._model()
        with self.assertRaises(NotImplementedError):
            SolverCoupled(
                model,
                [
                    SolverCoupled.Entry("a", _StepCountingCopySolver, particles=[0, 1]),
                    SolverCoupled.Entry("b", _StepCountingCopySolver, particles=[2], substeps=2),
                ],
            )
        SolverCoupled(
            model,
            [
                SolverCoupled.Entry("a", _StepCountingCopySolver, particles=[0, 1], substeps=2),
                SolverCoupled.Entry("b", _StepCountingCopySolver, particles=[2]),
            ],
        )
        # A KINEMATIC particle without ACTIVE is inactive and does not block substepping.
        flags = model.particle_flags.numpy()
        flags[2] = int(ParticleFlags.KINEMATIC)
        model.particle_flags.assign(flags)
        SolverCoupled(
            model,
            [
                SolverCoupled.Entry("a", _StepCountingCopySolver, particles=[0, 1]),
                SolverCoupled.Entry("b", _StepCountingCopySolver, particles=[2], substeps=2),
            ],
        )

    def test_mark_proxy_particles_rejects_kinematic(self):
        """Refuse to turn a KINEMATIC particle into a coupling proxy."""
        view = ModelView(self._model(), "test")
        with self.assertRaises(ValueError):
            view.mark_proxy_particles(wp.array([2], dtype=int, device="cpu"))
        view.mark_proxy_particles(wp.array([0], dtype=int, device="cpu"))
        self.assertTrue(view.particle_flags.numpy()[0] & int(ParticleFlags.PROXY))


if __name__ == "__main__":
    unittest.main()
