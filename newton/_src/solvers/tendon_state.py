# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared routed-tendon solver state helpers.

The routed tendon geometry is solver-independent: XPBD and VBD both need the
same tangent attachments, mutable free-span rest lengths, and segment-to-guide
mapping before applying their own numerical solve.
"""

from __future__ import annotations

import math
import operator

import numpy as np
import warp as wp

from ..sim import Model, State
from ..sim.tendon import TendonGuideFlags, TendonGuideType
from .solver import SolverBase
from .tendon_kernels import (
    TendonElasticity,
    export_tendon_segment_observables,
    initialize_tendon_wraps,
    load_tendon_history,
    mark_tendon_initialized,
    mark_tendon_rebaseline_worlds,
    prepare_tendon_route,
    rebaseline_tendon_attachments,
    reset_tendon_state_array,
    save_tendon_history,
    snapshot_tendon_extension,
    snapshot_tendon_guide_active,
    solve_tendon_material,
    update_tendon_attachments,
    update_tendon_cone_rows,
    update_tendon_guide_active,
)
from .tendon_material import TendonMaterialStatus
from .tendon_material_parallel import _direct_parallel_ids, project_parallel
from .tendon_material_state import _create_tendon_material_workspace, solve_tendon_material_direct
from .tendon_wrap_material import WrapMaterial

_TENDON_SEGMENT_STATE_FIELDS = (
    "tendon_segment_material_length",
    "tendon_segment_material_length_step",
    "tendon_segment_route_rest_length",
    "tendon_segment_stretch",
    "tendon_segment_material_tension",
    "tendon_segment_damping_tension",
    "tendon_segment_attachment_l",
    "tendon_segment_attachment_r",
    "tendon_segment_length",
    "tendon_segment_attachment_l_local",
    "tendon_segment_attachment_r_local",
    "tendon_segment_attachment_l_local_step",
    "tendon_segment_attachment_r_local_step",
    "tendon_segment_lambda",
    "tendon_segment_delta_lambda",
    "tendon_segment_rolling_delta_l",
    "tendon_segment_rolling_delta_r",
    "tendon_segment_active",
    "tendon_segment_active_guide_l",
    "tendon_segment_active_guide_r",
    "tendon_segment_active_damping",
)
_TENDON_GUIDE_STATE_FIELDS = (
    "tendon_guide_active",
    "tendon_guide_active_step",
    "tendon_guide_wrap_angle",
    "tendon_guide_wrap_angle_step",
    "tendon_guide_route_rest_length",
    "tendon_guide_cone_seg_l",
    "tendon_guide_cone_seg_r",
    "tendon_guide_cap_ratio",
)
_TENDON_STATE_FIELDS = (
    "tendon_cone_sweep_count",
    "tendon_total_cable",
    "_tendon_material_failure",
)


def _transform_point_np(pose: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Apply a Newton transform (px,py,pz,qx,qy,qz,qw) to a 3D point using numpy."""
    p = pose[:3]
    q = pose[3:]
    t = 2.0 * np.cross(q[:3], point)
    return point + q[3] * t + np.cross(q[:3], t) + p


def _transform_vector_np(pose: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Rotate a 3D vector by the quaternion in a Newton transform."""
    q = pose[3:]
    t = 2.0 * np.cross(q[:3], vec)
    return vec + q[3] * t + np.cross(q[:3], t)


def _tangent_point_circle_np(
    point: np.ndarray,
    center: np.ndarray,
    radius: float,
    plane_normal: np.ndarray,
    orientation: int,
) -> np.ndarray:
    """Compute the tangent point on a circle from an external point."""
    point = np.asarray(point, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)
    normal = np.asarray(plane_normal, dtype=np.float64)
    normal = normal / max(float(np.linalg.norm(normal)), 1.0e-12)

    d = center - point
    d_proj = d - np.dot(d, normal) * normal
    dist = float(np.linalg.norm(d_proj))
    if dist <= radius:
        if dist <= 1.0e-8 * radius:
            fallback = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if abs(normal[0]) > 0.9:
                fallback = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            fallback -= np.dot(fallback, normal) * normal
            return center + radius * fallback / float(np.linalg.norm(fallback))
        return center - radius * d_proj / dist

    u = d_proj / dist
    v = np.cross(normal, u)
    phi = np.arcsin(min(radius / dist, 1.0))
    angle = -0.5 * np.pi - phi if orientation > 0 else 0.5 * np.pi + phi
    return center + radius * (np.cos(angle) * u + np.sin(angle) * v)


def _segment_attachment_points_np(
    center_l: np.ndarray,
    center_r: np.ndarray,
    type_l: int,
    type_r: int,
    radius_l: float,
    radius_r: float,
    orient_l: int,
    orient_r: int,
    normal_l: np.ndarray,
    normal_r: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute free-span endpoints with the same tangent cases as the Warp kernel."""
    new_l = np.asarray(center_l, dtype=np.float64)
    new_r = np.asarray(center_r, dtype=np.float64)
    rolling = int(TendonGuideType.ROLLER)

    if type_l == rolling and type_r == rolling and radius_l > 0.0 and radius_r > 0.0:
        # Match _parallel_circle_tangents, including its tilted-axis seed.
        delta = new_r - new_l
        n_l = np.asarray(normal_l, dtype=np.float64)
        n_r = np.asarray(normal_r, dtype=np.float64)
        n_l = n_l / max(float(np.linalg.norm(n_l)), 1.0e-12)
        n_r = n_r / max(float(np.linalg.norm(n_r)), 1.0e-12)
        alignment = float(np.dot(n_l, n_r))
        delta = delta - np.dot(delta, n_l) * n_l
        distance = float(np.linalg.norm(delta))
        side = 1.0 if orient_l * orient_r * alignment > 0.0 else -1.0
        radius_delta = radius_l - side * radius_r
        if distance > abs(radius_delta):
            along = delta / distance
            h = radius_delta / distance
            radial = h * along - orient_l * np.sqrt(max(0.0, 1.0 - h * h)) * np.cross(n_l, along)
            radial_r = radial - np.dot(radial, n_r) * n_r
            length_r = float(np.linalg.norm(radial_r))
            if length_r > 1.0e-8:
                new_l = new_l + radius_l * radial
                new_r = new_r + side * radius_r * radial_r / length_r
                if np.dot(np.cross(n_l, n_r), np.cross(n_l, n_r)) <= 1.0e-12:
                    return new_l, new_r
        for _iter in range(10):
            new_r = _tangent_point_circle_np(new_l, center_r, radius_r, normal_r, orient_r)
            new_l = _tangent_point_circle_np(new_r, center_l, radius_l, normal_l, -orient_l)
    elif type_l == rolling and radius_l > 0.0:
        new_l = _tangent_point_circle_np(center_r, center_l, radius_l, normal_l, -orient_l)
        new_r = np.asarray(center_r, dtype=np.float64)
    elif type_r == rolling and radius_r > 0.0:
        new_l = np.asarray(center_l, dtype=np.float64)
        new_r = _tangent_point_circle_np(center_l, center_r, radius_r, normal_r, orient_r)

    return new_l, new_r


_TENDON_HISTORY_FIELDS = (
    "tendon_segment_material_length",
    "tendon_segment_attachment_l_local",
    "tendon_segment_attachment_r_local",
    "tendon_guide_active",
    "tendon_guide_wrap_angle",
    "_tendon_material_failure",
)

_TENDON_FIXED_MODEL_FIELDS = (
    "tendon_start",
    "tendon_world",
    "tendon_guide_body",
    "tendon_guide_type",
    "tendon_guide_radius",
    "tendon_guide_orientation",
    "tendon_guide_initial_turns",
    "tendon_guide_wrap_split_count",
    "tendon_guide_wrap_split_ratio",
    "tendon_guide_flags",
    "tendon_guide_offset",
    "tendon_guide_axis",
)


class TendonStateMixin:
    """Shared routing workspace; persistent material history belongs to State."""

    _tendon_sweep_limit: int | None = None

    @property
    def tendon_max_sweeps(self) -> int | None:
        """Explicit capstan material sweep limit, or ``None`` for automatic budgets."""
        return self._tendon_sweep_limit

    @property
    def _tendon_sweep_budget(self) -> int:
        """Sweep limit passed to kernels; automatic budgets allow up to 256 sweeps."""
        return 256 if self._tendon_sweep_limit is None else self._tendon_sweep_limit

    @tendon_max_sweeps.setter
    def tendon_max_sweeps(self, value: int | None) -> None:
        if value is not None:
            try:
                value = operator.index(value)
            except TypeError as error:
                raise ValueError("tendon_max_sweeps must be a positive 32-bit integer") from error
            if not 1 <= value <= 2147483647:
                raise ValueError("tendon_max_sweeps must be a positive 32-bit integer")
        self._tendon_sweep_limit = value

    def _solve_tendon_material(
        self,
        body_q: wp.array[wp.transform],
        body_qd: wp.array[wp.spatial_vector],
        body_q_prev: wp.array[wp.transform],
        dt: float,
        *,
        damping_from_pose_delta: bool,
        accepted_pose: bool,
    ) -> None:
        """Dispatch material projection with identical geometry and damping inputs."""
        model = self.model
        ordinary = None
        if self._wrap_material is not None:
            if self._wrap_material.count:
                self._wrap_material.solve(
                    self, body_q, body_qd, body_q_prev, dt, damping_from_pose_delta, accepted_pose
                )
            ordinary = self._wrap_material.ordinary
            if ordinary is None:
                return
        inputs = [
            body_q,
            body_qd,
            body_q_prev,
            model.body_com,
            model.tendon_start,
            model.tendon_guide_body,
            model.tendon_guide_type,
            model.tendon_guide_radius,
            self.tendon_guide_wrap_angle,
            model.tendon_guide_offset,
            model.tendon_guide_axis,
            self.tendon_segment_material_length,
            self.tendon_segment_material_length_step,
            self.tendon_segment_route_rest_length,
            self.tendon_segment_stretch,
            self._tendon_extension_start,
            self._tendon_other_rates,
            self.tendon_segment_damping_tension,
            self.tendon_segment_active,
            self.tendon_segment_active_guide_l,
            self.tendon_segment_active_guide_r,
            self.tendon_segment_active_damping,
            self.tendon_guide_active,
            self.tendon_guide_active_step,
            self.tendon_segment_attachment_l,
            self.tendon_segment_attachment_r,
            self.tendon_segment_length,
            self.tendon_segment_attachment_l_local,
            self.tendon_segment_attachment_r_local,
            self.tendon_segment_rolling_delta_l,
            self.tendon_segment_rolling_delta_r,
            self.tendon_guide_cone_seg_l,
            self.tendon_guide_cone_seg_r,
            self.tendon_guide_cap_ratio,
            self.tendon_cone_sweep_count,
            int(damping_from_pose_delta),
            dt,
            1,
            1,
        ]
        if self.tendon_material_direct:
            kernel = solve_tendon_material_direct
            inputs.extend(
                [
                    self._tendon_guide_material_transfer,
                    self._tendon_material_workspace,
                    self._tendon_material_failure,
                    int(accepted_pose),
                    self._tendon_sweep_budget,
                    self.tendon_settle_tol,
                    self.tendon_settle_atol,
                    self._tendon_elasticity,
                    self._tendon_compliance_floor,
                ]
            )
        else:
            kernel = solve_tendon_material
            inputs.extend(
                [
                    1,
                    self._tendon_sweep_budget,
                    self.tendon_settle_tol,
                    self.tendon_settle_atol,
                    int(accepted_pose),
                    self._tendon_guide_material_transfer,
                    self._tendon_material_failure,
                    self._tendon_elasticity,
                    self._tendon_compliance_floor,
                ]
            )
        if self._native_kan_ids is not None:
            if self._native_scalar_ids is not None:
                wp.launch(
                    kernel,
                    dim=self._native_scalar_ids.size,
                    inputs=[*inputs, self._native_scalar_ids, 0],
                    device=model.device,
                )
            ids = self._native_kan_ids
            ws = self._tendon_material_workspace
            wp.launch(kernel, dim=ids.size, inputs=[*inputs, ids, 1], device=model.device)
            wp.launch(
                project_parallel,
                dim=32 * ids.size,
                block_dim=32,
                device=model.device,
                inputs=[
                    dt,
                    self._tendon_compliance_floor,
                    ids,
                    model.tendon_start,
                    self._native_kan_ends,
                    self._native_kan_roots,
                    self.tendon_segment_active,
                    self.tendon_guide_cone_seg_l,
                    self.tendon_guide_cone_seg_r,
                    self.tendon_segment_length,
                    self.tendon_segment_stretch,
                    self._tendon_extension_start,
                    self.tendon_guide_cap_ratio,
                    model.tendon_compliance,
                    model.tendon_damping,
                    self.tendon_segment_damping_tension,
                    self.tendon_segment_active_damping,
                    self._tendon_other_rates,
                    ws.kan_flow,
                    self._native_kan_warm,
                    ws.kan_ok,
                ],
            )
            wp.launch(kernel, dim=ids.size, inputs=[*inputs, ids, 2], device=model.device)
            return
        inputs.append(ordinary)
        if self.tendon_material_direct:
            inputs.append(0)
        wp.launch(
            kernel,
            dim=ordinary.size if ordinary is not None else model.tendon_count,
            inputs=inputs,
            device=model.device,
        )

    def _validate_tendon_material_states(self, state_in: State, state_out: State) -> None:
        if self.model._tendon_wrap_layout != self._wrap_layout:
            raise ValueError("Reconstruct the solver after changing the elastic wrap layout")
        if state_in._tendon_wrap_layout != self._wrap_layout or state_out._tendon_wrap_layout != self._wrap_layout:
            raise ValueError("Reset both tendon states after changing the elastic wrap layout")
        if self.tendon_material_direct != self._tendon_material_direct_enabled:
            raise ValueError("Reconstruct the solver to change tendon_material_direct")
        if self.tendon_material_direct and (state_in.requires_grad or state_out.requires_grad):
            raise NotImplementedError("The direct tendon material solve is not differentiable")

    def check_tendon_material(self, state: State) -> None:
        """Raise for a latched material-transfer failure at an accepted pose.

        .. experimental::
            The ``check_tendon_material()`` method is experimental in both material modes.

        This check synchronizes with the device. Call it outside CUDA
        graph capture after stepping or replay, before consuming the result. A
        failure remains in the State through subsequent steps and State.assign().
        Discard the affected trajectory; correct its input and reset its tendon
        history before trying again. A successful sweep fallback does not latch a failure.

        Args:
            state: Trajectory to inspect, belonging to this solver's model.

        Raises:
            RuntimeError: At an accepted pose, sweeps added material or the direct solver failed to find a valid result.
        """
        if state._tendon_material_failure is None:
            return
        failure = state._tendon_material_failure.numpy()
        failed = np.flatnonzero(failure[:, 0])
        if failed.size:
            worlds = self.model.tendon_world.numpy()
            details = []
            for tendon in failed:
                code, component = map(int, failure[tendon])
                where = f"world {worlds[tendon]}, tendon {tendon}"
                if component >= 0:
                    where += f", component starting at segment {component}"
                details.append(f"{TendonMaterialStatus(code).name} ({code}), {where}")
            raise RuntimeError(
                f"Tendon material solve failed: {'; '.join(details)}. Discard the affected trajectory, "
                "correct its input, and reset its tendon history before retrying."
            )

    _TENDON_OBSERVABLES = frozenset(
        {
            SolverBase.ObservableKind.TENDON_SEGMENT_TENSION,
            SolverBase.ObservableKind.TENDON_SEGMENT_LENGTH,
            SolverBase.ObservableKind.TENDON_SEGMENT_ELONGATION,
            SolverBase.ObservableKind.TENDON_SEGMENT_ACTIVE,
        }
    )

    def _export_tendon_observables(self, obs: SolverBase.Observables | None) -> None:
        if obs is None or not self.model.tendon_segment_count or self._TENDON_OBSERVABLES.isdisjoint(obs.kinds):
            return
        wp.launch(
            export_tendon_segment_observables,
            dim=self.model.tendon_segment_count,
            inputs=[
                self.tendon_segment_active,
                self.tendon_segment_attachment_l,
                self.tendon_segment_attachment_r,
                self.tendon_segment_material_length,
                self._tendon_elasticity,
                self.tendon_segment_material_tension,
                self.tendon_segment_damping_tension,
            ],
            outputs=[
                obs.tendon_segment_tension,
                obs.tendon_segment_length,
                obs.tendon_segment_elongation,
                obs.tendon_segment_active,
            ],
            device=self.model.device,
        )

    def _load_tendon_history(self, state: State) -> None:
        """Restore the input trajectory before updating its route or material."""
        if not self.model.tendon_count:
            return
        wp.launch(
            load_tendon_history,
            dim=self.model.tendon_guide_count,
            inputs=[
                self.model.tendon_start,
                self.tendon_guide_tendon,
                state._tendon_initialized,
                *[getattr(state, name) for name in _TENDON_HISTORY_FIELDS],
                *[self._tendon_initial_state[name] for name in _TENDON_HISTORY_FIELDS],
            ],
            outputs=[*[getattr(self, name) for name in _TENDON_HISTORY_FIELDS], self.tendon_guide_wrap_angle_step],
            device=self.model.device,
        )
        if self._wrap_material is not None:
            self._wrap_material.load(state, self)
        if self._native_kan_ids is not None:
            self._native_kan_warm.zero_()
        if self._wrap_material is not None and self.tendon_material_direct:
            self._wrap_material.workspace.valid.zero_()
        wp.copy(self._tendon_pose_rebaseline_mask, state._tendon_rebaseline)
        if self._tendon_material_workspace is not None:
            # Cache guesses must not depend on which trajectory last used this solver.
            # Keep warm starts within the step, but replay each State from the same cold start.
            self._tendon_material_workspace.valid.zero_()

    def _save_tendon_history(self, state: State) -> None:
        """Write persistent history to the output trajectory, including under graph capture."""
        if not self.model.tendon_count:
            return
        wp.launch(
            save_tendon_history,
            dim=self.model.tendon_guide_count,
            inputs=[
                self.model.tendon_start,
                self.tendon_guide_tendon,
                *[getattr(self, name) for name in _TENDON_HISTORY_FIELDS],
            ],
            outputs=[*[getattr(state, name) for name in _TENDON_HISTORY_FIELDS], state._tendon_initialized],
            device=self.model.device,
        )
        if self._wrap_material is not None:
            self._wrap_material.save(state)
        state._tendon_rebaseline.zero_()

    def _refresh_tendon_properties(self) -> None:
        """Refresh authored reset lengths; material-only edits preserve trajectory history.

        This host-side notification must run outside CUDA graph capture. Route
        topology and guide geometry are immutable for the lifetime of a solver.
        Rest-length edits update the reset baseline only. Existing trajectories
        retain their material history until explicitly reset.
        """
        model = self.model
        if not model.tendon_count:
            return
        for name, original in self._tendon_fixed_model_values.items():
            if not np.array_equal(getattr(model, name).numpy(), original):
                raise ValueError(f"Changing {name} requires reconstructing the tendon model and solver")
        for name in (
            "tendon_guide_mu",
            "tendon_segment_material_length",
        ):
            value = getattr(model, name).numpy()
            count = model.tendon_guide_count if name == "tendon_guide_mu" else model.tendon_segment_count
            if value.shape != (count,) or not np.isfinite(value).all():
                raise ValueError(f"{name} must contain {count} finite values")
            if name != "tendon_segment_material_length" and (value < 0).any():
                raise ValueError(f"{name} must be non-negative")
        self._bind_tendon_elasticity(model)
        rest = model.tendon_segment_material_length.numpy()
        if np.array_equal(rest, self._tendon_authored_rest_length):
            return

        # Build the same baseline as a newly constructed solver, but copy into
        # existing buffers so captured step graphs retain valid array addresses.
        initial = TendonStateMixin()
        initial.model = model
        initial.tendon_max_sweeps = self._tendon_sweep_limit
        initial.tendon_settle_tol = self.tendon_settle_tol
        initial.tendon_settle_atol = self.tendon_settle_atol
        initial.tendon_activation_tol = self.tendon_activation_tol
        initial._init_tendon_state(model)
        self._tendon_max_material = np.maximum(self._tendon_max_material, initial._tendon_max_material)
        for name, array in self._tendon_initial_state.items():
            wp.copy(array, initial._tendon_initial_state[name])
        if self._wrap_material is not None:
            wp.copy(self._wrap_material.baseline, initial._wrap_material.baseline)
        wp.copy(self.tendon_guide_route_rest_length, initial.tendon_guide_route_rest_length)
        self._tendon_authored_rest_length = rest.copy()

    def _bind_tendon_elasticity(self, model: Model) -> None:
        for name in ("tendon_compliance", "tendon_damping"):
            array = getattr(model, name)
            if not isinstance(array, wp.array) or array.shape != (model.tendon_count,):
                raise ValueError(f"{name} must have shape ({model.tendon_count},)")
            if array.dtype != wp.float32 or array.device != model.device:
                raise ValueError(f"{name} must be a float32 array on {model.device}")
        c = model.tendon_compliance.numpy()
        d = model.tendon_damping.numpy()
        if not np.all(np.isfinite(c) & ((c == 0.0) | (c >= np.finfo(np.float32).tiny))):
            raise ValueError("Tendon compliance must be zero or a finite positive float32 normal value [1/N]")
        if not np.all(np.isfinite(d) & (d >= 0.0)):
            raise ValueError("Tendon damping must be finite and non-negative [N·s]")
        if np.any((c == 0.0) & (d > 0.0)):
            raise ValueError("Positive tendon damping requires positive tendon compliance")
        if self._wrap_configured is not None and not np.array_equal(
            self._wrap_configured & (c > 0.0), self._wrap_resolved
        ):
            raise ValueError(
                "Switching between elastic and inextensible roller material requires reconstructing the solver and resetting tendon state"
            )
        if hasattr(self, "_tendon_max_material"):
            self._validate_tendon_compliance(c, self._tendon_max_material)
        self._tendon_elasticity.compliance = model.tendon_compliance
        self._tendon_elasticity.damping = model.tendon_damping
        if self._wrap_material is not None:
            self._wrap_material.mesh.law.compliance = model.tendon_compliance
            self._wrap_material.mesh.law.damping = model.tendon_damping

    @staticmethod
    def _validate_tendon_compliance(compliance: np.ndarray, material: np.ndarray) -> None:
        # Slip may concentrate all available material in one segment.
        if np.any(compliance.astype(np.float64) * material > np.finfo(np.float32).max):
            raise ValueError("Tendon compliance times available material length exceeds the float32 range")

    def _init_tendon_state(self, model: Model) -> None:
        """Allocate mutable tendon state arrays and build segment/guide mappings."""
        if model.tendon_segment_count > 0 and model.requires_grad:
            raise NotImplementedError(
                "Routed tendon simulation is not differentiable; finalize the model with requires_grad=False"
            )

        self._has_dynamic_tendon_guides = False
        self._tendon_initial_state = {}
        self._wrap_material = None
        self._native_kan_ids = None
        self._wrap_configured = None
        self._wrap_resolved = None
        self._wrap_layout = ""
        self._tendon_segment_world = None
        self._tendon_guide_world = None
        self._tendon_world = None
        self._tendon_pose_rebaseline_mask = None
        self.tendon_material_direct = getattr(self, "tendon_material_direct", False)
        self._tendon_material_direct_enabled = self.tendon_material_direct
        self._tendon_material_workspace = None
        self._tendon_material_failure = None
        self._tendon_elasticity = TendonElasticity()
        self._tendon_compliance_floor = 0.0
        if model.tendon_count:
            self._bind_tendon_elasticity(model)
        if self.tendon_material_direct:
            self._tendon_material_workspace = _create_tendon_material_workspace(model)
        # Solver-level cable cone parameters (a solver may override before calling this).
        if not hasattr(self, "tendon_settle_tol"):
            self.tendon_settle_tol = 1.0e-3
        if not hasattr(self, "tendon_settle_atol"):
            self.tendon_settle_atol = 1.0e-6
        if not hasattr(self, "tendon_activation_tol"):
            self.tendon_activation_tol = 2.0e-3
        for name in ("tendon_settle_tol", "tendon_settle_atol"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not 0.0 <= self.tendon_activation_tol < 1.0:
            raise ValueError(
                f"tendon_activation_tol must be between 0 (inclusive) and 1 (exclusive), "
                f"got {self.tendon_activation_tol}"
            )
        if model.tendon_segment_count == 0:
            self.tendon_segment_material_length = None
            self.tendon_segment_material_length_step = None
            self.tendon_segment_route_rest_length = None
            self.tendon_segment_stretch = None
            self.tendon_segment_material_tension = None
            self.tendon_segment_damping_tension = None
            self.tendon_segment_attachment_l = None
            self.tendon_segment_attachment_r = None
            self._tendon_extension_start = None
            self._tendon_other_rates = None
            self.tendon_segment_length = None
            self.tendon_segment_attachment_l_local = None
            self.tendon_segment_attachment_r_local = None
            self.tendon_segment_attachment_l_local_step = None
            self.tendon_segment_attachment_r_local_step = None
            self.tendon_segment_lambda = None
            self.tendon_segment_delta_lambda = None
            self.tendon_segment_rolling_delta_l = None
            self.tendon_segment_rolling_delta_r = None
            self.tendon_cone_sweep_count = None
            self.tendon_segment_guide_l = None
            self.tendon_segment_active = None
            self.tendon_segment_active_guide_l = None
            self.tendon_segment_active_guide_r = None
            self.tendon_segment_active_damping = None
            self.tendon_guide_active = None
            self.tendon_guide_active_step = None
            self.tendon_guide_wrap_angle = None
            self.tendon_guide_wrap_angle_step = None
            self.tendon_guide_route_rest_length = None
            self.tendon_guide_seg_left = None
            self.tendon_guide_tendon = None
            self.tendon_guide_cone_seg_l = None
            self.tendon_guide_cone_seg_r = None
            self.tendon_guide_cap_ratio = None
            self._tendon_guide_material_transfer = None
            self.tendon_total_cable = None
            return

        with wp.ScopedDevice(model.device):
            self.tendon_segment_attachment_l = wp.zeros(model.tendon_segment_count, dtype=wp.vec3)
            self.tendon_segment_attachment_r = wp.zeros(model.tendon_segment_count, dtype=wp.vec3)
            self._tendon_extension_start = wp.zeros(model.tendon_segment_count, dtype=float)
            self._tendon_other_rates = wp.zeros(model.tendon_segment_count, dtype=wp.vec2)
            self.tendon_segment_length = wp.zeros(model.tendon_segment_count, dtype=float)
            self.tendon_segment_attachment_l_local = wp.zeros(model.tendon_segment_count, dtype=wp.vec3)
            self.tendon_segment_attachment_r_local = wp.zeros(model.tendon_segment_count, dtype=wp.vec3)
            self.tendon_segment_attachment_l_local_step = wp.zeros(model.tendon_segment_count, dtype=wp.vec3)
            self.tendon_segment_attachment_r_local_step = wp.zeros(model.tendon_segment_count, dtype=wp.vec3)
            # Unilateral constitutive tension; the signed damping term is reported separately.
            self.tendon_segment_material_tension = wp.zeros(model.tendon_segment_count, dtype=float)
            self.tendon_segment_lambda = wp.zeros(model.tendon_segment_count, dtype=float)
            self.tendon_segment_delta_lambda = wp.zeros(model.tendon_segment_count, dtype=float)
            self.tendon_segment_rolling_delta_l = wp.zeros(model.tendon_segment_count, dtype=float)
            self.tendon_segment_rolling_delta_r = wp.zeros(model.tendon_segment_count, dtype=float)
            # Cached instantaneous damping term used by routing and slip projections.
            self.tendon_segment_damping_tension = wp.zeros(model.tendon_segment_count, dtype=float)
            self.tendon_cone_sweep_count = wp.zeros(model.tendon_count, dtype=wp.int32)
            self.tendon_segment_active = wp.ones(model.tendon_segment_count, dtype=wp.int32)
            self.tendon_segment_active_guide_l = wp.zeros(model.tendon_segment_count, dtype=wp.int32)
            self.tendon_segment_active_guide_r = wp.zeros(model.tendon_segment_count, dtype=wp.int32)
            self.tendon_segment_active_damping = wp.zeros(model.tendon_segment_count, dtype=float)
            self.tendon_guide_active = wp.ones(model.tendon_guide_count, dtype=bool)
            self.tendon_guide_active_step = wp.ones(model.tendon_guide_count, dtype=bool)
            self.tendon_guide_wrap_angle = wp.zeros(model.tendon_guide_count, dtype=float)
            self.tendon_guide_wrap_angle_step = wp.zeros_like(self.tendon_guide_wrap_angle)
            self.tendon_guide_route_rest_length = wp.zeros(model.tendon_guide_count, dtype=float)
            self.tendon_guide_cone_seg_l = wp.full(model.tendon_guide_count, -1, dtype=wp.int32)
            self.tendon_guide_cone_seg_r = wp.full(model.tendon_guide_count, -1, dtype=wp.int32)
            self.tendon_guide_cap_ratio = wp.ones(model.tendon_guide_count, dtype=float)
            # Per-call scratch, reset by solve_tendon_material; not trajectory history.
            self._tendon_guide_material_transfer = wp.zeros(model.tendon_guide_count, dtype=float)
            self.tendon_total_cable = wp.zeros(model.tendon_count, dtype=float)
            self._tendon_material_failure = wp.full(model.tendon_count, wp.vec2i(0, -1), dtype=wp.vec2i)

            tendon_start_np = model.tendon_start.numpy()
            seg_guide_l = []
            guide_seg_left = np.full(model.tendon_guide_count, -1, dtype=np.int32)
            guide_tendon = np.empty(model.tendon_guide_count, dtype=np.int32)
            seg = 0
            for t in range(model.tendon_count):
                start = tendon_start_np[t]
                end = tendon_start_np[t + 1]
                guide_tendon[start:end] = t
                for guide_idx in range(start, end - 1):
                    seg_guide_l.append(guide_idx)
                    if guide_idx + 1 < end - 1:
                        guide_seg_left[guide_idx + 1] = seg
                    seg += 1

            self.tendon_segment_guide_l = wp.array(seg_guide_l, dtype=wp.int32, device=model.device)
            self.tendon_segment_active_guide_l = wp.array(seg_guide_l, dtype=wp.int32, device=model.device)
            self.tendon_segment_active_guide_r = wp.array(
                np.asarray(seg_guide_l, dtype=np.int32) + 1, dtype=wp.int32, device=model.device
            )
            self.tendon_guide_seg_left = wp.array(guide_seg_left, dtype=wp.int32, device=model.device)
            self.tendon_guide_tendon = wp.array(guide_tendon, dtype=wp.int32, device=model.device)
            self._tendon_elasticity.segment_tendon = wp.array(guide_tendon[seg_guide_l], dtype=int)

            rest_np = model.tendon_segment_material_length.numpy().copy()
            auto_mask = rest_np < 0.0
            rest_np[auto_mask] = 0.0
            self.tendon_segment_material_length = wp.array(rest_np, dtype=float, device=model.device)
            self.tendon_segment_material_length_step = wp.array(rest_np.copy(), dtype=float, device=model.device)
            self.tendon_segment_route_rest_length = wp.array(rest_np.copy(), dtype=float, device=model.device)
            # scratch: per-segment stretch d = len - rest, snapshot+telescoped inside the capstan
            # transport (kept at its own scale so stiff-cable friction transfers survive float32)
            self.tendon_segment_stretch = wp.zeros_like(self.tendon_segment_material_length)

            guide_type_np = model.tendon_guide_type.numpy()
            guide_flags_np = model.tendon_guide_flags.numpy()
            self._has_dynamic_tendon_guides = bool(
                np.any(
                    (guide_type_np == int(TendonGuideType.ROLLER))
                    & ((guide_flags_np & int(TendonGuideFlags.DYNAMIC)) != 0)
                )
            )
            if self._has_dynamic_tendon_guides and model.body_q is not None:
                # No previous topology exists yet: an undefined bypass starts
                # inactive. A valid initial bypass uses the full contact radius.
                active_np = np.ones(model.tendon_guide_count, dtype=bool)
                active_np[
                    (guide_type_np == int(TendonGuideType.ROLLER))
                    & ((guide_flags_np & int(TendonGuideFlags.DYNAMIC)) != 0)
                    & (model.tendon_guide_radius.numpy() > 0.0)
                ] = False
                self.tendon_guide_active.assign(active_np)
                # Resolve the initial topology before measuring its free-span rest lengths.
                self._update_tendon_guide_active(model, model.body_q, initialize=True)
                wp.copy(self.tendon_guide_active_step, self.tendon_guide_active)

            route_rest_np, route_seg_mask = self._compute_active_route_rest_lengths(model)
            self.tendon_guide_route_rest_length = wp.array(route_rest_np, dtype=float, device=model.device)

            self._init_tendon_attachment_points(model, auto_mask, route_seg_mask)
            self._cache_tendon_initial_state(model)

    def _snapshot_tendon_step_state(self) -> None:
        """Snapshot mutable tendon material state at the start of a time step."""
        if self.tendon_segment_material_length is None:
            return

        wp.copy(self.tendon_segment_material_length_step, self.tendon_segment_material_length)
        wp.copy(self.tendon_segment_attachment_l_local_step, self.tendon_segment_attachment_l_local)
        wp.copy(self.tendon_segment_attachment_r_local_step, self.tendon_segment_attachment_r_local)
        if self._has_dynamic_tendon_guides:
            wp.launch(
                kernel=snapshot_tendon_guide_active,
                dim=self.tendon_guide_active.shape[0],
                inputs=[self.tendon_guide_active, self.tendon_guide_active_step, self.model.tendon_guide_flags],
                device=self.tendon_guide_active.device,
            )

    def _update_tendon_guide_active(
        self, model: Model, body_q: wp.array[wp.transform], *, initialize: bool = False
    ) -> None:
        """Update solver-owned dynamic routing flags from the current body poses."""
        if not self._has_dynamic_tendon_guides:
            return

        wp.launch(
            kernel=update_tendon_guide_active,
            dim=model.tendon_count,
            inputs=[
                body_q,
                model.tendon_start,
                model.tendon_guide_body,
                model.tendon_guide_type,
                model.tendon_guide_flags,
                model.tendon_guide_radius,
                model.tendon_guide_orientation,
                model.tendon_guide_offset,
                model.tendon_guide_axis,
                0.0 if initialize else self.tendon_activation_tol,
                model.tendon_guide_initial_turns,
                self.tendon_guide_active_step,
                self.tendon_guide_wrap_angle_step,
                self.tendon_segment_attachment_l_local_step,
                self.tendon_segment_attachment_r_local_step,
                int(initialize),
                self.tendon_guide_active,
            ],
            device=model.device,
        )

    def _prepare_tendon_route(
        self,
        model: Model,
        compliance_floor: float = 0.0,
        initialize: bool = False,
    ) -> None:
        """Build the active route and merged segment properties for one solver step."""
        self._tendon_compliance_floor = compliance_floor
        if model.tendon_segment_count == 0:
            return

        wp.launch(
            kernel=prepare_tendon_route,
            dim=model.tendon_count,
            inputs=[
                model.tendon_start,
                model.tendon_guide_type,
                model.tendon_guide_flags,
                model.tendon_guide_radius,
                model.tendon_segment_material_length,
                self.tendon_segment_material_length_step,
                self.tendon_guide_active,
                self.tendon_guide_active_step,
                self.tendon_guide_route_rest_length,
                self.tendon_guide_wrap_angle_step,
                int(initialize),
            ],
            outputs=[
                self.tendon_segment_attachment_r_local_step,
                self.tendon_segment_route_rest_length,
                self.tendon_segment_active,
                self.tendon_segment_active_guide_l,
                self.tendon_segment_active_guide_r,
                self.tendon_segment_active_damping,
            ],
            device=model.device,
        )

    def _update_tendon_attachments(
        self,
        model: Model,
        body_q: wp.array[wp.transform],
        rolling: int,
        body_qd: wp.array[wp.spatial_vector] | None = None,
        kinematic_dt: float = 0.0,
    ) -> None:
        wp.launch(
            kernel=update_tendon_attachments,
            dim=model.tendon_segment_count,
            inputs=[
                body_q,
                model.tendon_guide_body,
                model.tendon_guide_type,
                model.tendon_guide_radius,
                model.tendon_guide_orientation,
                model.tendon_guide_offset,
                model.tendon_guide_axis,
                self.tendon_segment_active,
                self.tendon_segment_active_guide_l,
                self.tendon_segment_active_guide_r,
                self.tendon_guide_active,
                self.tendon_guide_active_step,
                rolling,
                kinematic_dt,
                body_qd,
                model.body_com,
                model.body_flags,
            ],
            outputs=[
                self.tendon_segment_attachment_l_local_step,
                self.tendon_segment_attachment_r_local_step,
                self.tendon_segment_attachment_l,
                self.tendon_segment_attachment_r,
                self.tendon_segment_attachment_l_local,
                self.tendon_segment_attachment_r_local,
                self.tendon_segment_rolling_delta_l,
                self.tendon_segment_rolling_delta_r,
                self.tendon_segment_length,
            ],
            device=model.device,
        )

    def _snapshot_tendon_extension(
        self,
        body_q: wp.array[wp.transform],
        body_qd: wp.array[wp.spatial_vector] | None = None,
        kinematic_dt: float = 0.0,
    ) -> None:
        model = self.model
        self._update_tendon_attachments(model, body_q, 0, body_qd, kinematic_dt)
        if self._wrap_material is not None:
            wp.copy(self._wrap_material.mesh.initial_free_length, self.tendon_segment_length)
        wp.launch(
            snapshot_tendon_extension,
            dim=model.tendon_segment_count,
            inputs=[
                body_q,
                model.tendon_guide_body,
                model.tendon_guide_offset,
                model.tendon_guide_axis,
                model.tendon_guide_radius,
                model.tendon_guide_orientation,
                self.tendon_guide_active,
                self.tendon_guide_active_step,
                self.tendon_segment_active,
                self.tendon_segment_active_guide_l,
                self.tendon_segment_active_guide_r,
                self.tendon_segment_route_rest_length,
                self.tendon_segment_attachment_l,
                self.tendon_segment_attachment_r,
                self.tendon_segment_length,
                kinematic_dt,
                body_qd,
                model.body_com,
                model.body_flags,
                model.tendon_guide_flags,
                self.tendon_segment_active_damping,
                self._tendon_elasticity,
            ],
            outputs=[self._tendon_extension_start, self.tendon_guide_wrap_angle_step],
            device=model.device,
        )

    def _rebaseline_tendon_geometry(self, body_q: wp.array[wp.transform]) -> None:
        """Rebaseline reset-selected tangent history from the accepted pose."""
        if self.tendon_segment_material_length is None:
            return

        wp.launch(
            kernel=rebaseline_tendon_attachments,
            dim=self.model.tendon_segment_count,
            inputs=[
                body_q,
                self.model.tendon_guide_body,
                self.model.tendon_guide_type,
                self.model.tendon_guide_radius,
                self.model.tendon_guide_orientation,
                self.model.tendon_guide_offset,
                self.model.tendon_guide_axis,
                self.tendon_segment_active,
                self.tendon_segment_active_guide_l,
                self.tendon_segment_active_guide_r,
                self._tendon_segment_world,
                self._tendon_pose_rebaseline_mask,
                self.model.world_count,
            ],
            outputs=[
                self.tendon_segment_attachment_l_local,
                self.tendon_segment_attachment_r_local,
                self.tendon_segment_attachment_l_local_step,
                self.tendon_segment_attachment_r_local_step,
                self.tendon_segment_attachment_l,
                self.tendon_segment_attachment_r,
                self.tendon_segment_rolling_delta_l,
                self.tendon_segment_rolling_delta_r,
                self.tendon_segment_length,
            ],
            device=self.model.device,
        )
        self._tendon_pose_rebaseline_mask.zero_()

    def _update_tendon_cone_rows(
        self,
        model: Model,
        body_q: wp.array[wp.transform],
        report_unsupported_wrap: bool,
    ) -> None:
        """Cache geometry-dependent segment pairs and capstan ratios for material rows."""
        wp.launch(
            kernel=update_tendon_cone_rows,
            dim=model.tendon_guide_count,
            inputs=[
                body_q,
                model.tendon_start,
                self.tendon_guide_tendon,
                model.tendon_guide_body,
                model.tendon_guide_type,
                model.tendon_guide_flags,
                model.tendon_guide_radius,
                model.tendon_guide_orientation,
                model.tendon_guide_mu,
                model.tendon_guide_offset,
                model.tendon_guide_axis,
                self.tendon_guide_active,
                self.tendon_segment_active,
                self.tendon_segment_active_guide_l,
                self.tendon_segment_active_guide_r,
                self.tendon_segment_attachment_l,
                self.tendon_segment_attachment_r,
                self.tendon_segment_length,
                self.tendon_guide_wrap_angle_step,
                self.tendon_segment_rolling_delta_r,
                self.tendon_segment_rolling_delta_l,
                int(report_unsupported_wrap),
            ],
            outputs=[
                self.tendon_guide_cone_seg_l,
                self.tendon_guide_cone_seg_r,
                self.tendon_guide_cap_ratio,
                self.tendon_guide_wrap_angle,
            ],
            device=model.device,
        )

    def _compute_active_route_rest_lengths(self, model: Model) -> tuple[np.ndarray, np.ndarray]:
        """Compute bypass material lengths for dynamically routed rolling guides."""
        route_rest = np.zeros(model.tendon_guide_count, dtype=np.float32)
        route_seg_mask = np.zeros(model.tendon_segment_count, dtype=bool)
        body_q = model.body_q
        if body_q is None:
            return route_rest, route_seg_mask

        tendon_start = model.tendon_start.numpy()
        guide_body = model.tendon_guide_body.numpy()
        guide_type = model.tendon_guide_type.numpy()
        guide_radius = model.tendon_guide_radius.numpy()
        guide_orientation = model.tendon_guide_orientation.numpy()
        guide_flags = model.tendon_guide_flags.numpy()
        guide_active = self.tendon_guide_active.numpy()
        guide_offset = model.tendon_guide_offset.numpy()
        guide_axis = model.tendon_guide_axis.numpy()
        body_q_np = body_q.numpy()

        seg_base = 0
        for t in range(model.tendon_count):
            start = tendon_start[t]
            end = tendon_start[t + 1]
            for i in range(start + 1, end - 1):
                if (
                    guide_type[i] != int(TendonGuideType.ROLLER)
                    or (guide_flags[i] & int(TendonGuideFlags.DYNAMIC)) == 0
                ):
                    continue

                left_seg = seg_base + (i - start) - 1
                right_seg = left_seg + 1
                if not guide_active[i]:
                    route_seg_mask[left_seg] = True
                    route_seg_mask[right_seg] = True

                guide_l = i - 1
                guide_r = i + 1
                pose_l = body_q_np[guide_body[guide_l]] if guide_body[guide_l] >= 0 else wp.transform_identity()
                pose_r = body_q_np[guide_body[guide_r]] if guide_body[guide_r] >= 0 else wp.transform_identity()
                center_l = _transform_point_np(pose_l, guide_offset[guide_l]).astype(np.float64)
                center_r = _transform_point_np(pose_r, guide_offset[guide_r]).astype(np.float64)
                normal_l = _transform_vector_np(pose_l, guide_axis[guide_l])
                normal_r = _transform_vector_np(pose_r, guide_axis[guide_r])
                p0, p1 = _segment_attachment_points_np(
                    center_l,
                    center_r,
                    int(guide_type[guide_l]),
                    int(guide_type[guide_r]),
                    float(guide_radius[guide_l]),
                    float(guide_radius[guide_r]),
                    int(guide_orientation[guide_l]),
                    int(guide_orientation[guide_r]),
                    normal_l,
                    normal_r,
                )
                route_rest[i] = float(np.linalg.norm(p1 - p0))

            seg_base += end - start - 1

        return route_rest, route_seg_mask

    def _init_tendon_attachment_points(self, model: Model, auto_mask: np.ndarray, route_seg_mask: np.ndarray) -> None:
        """Compute initial tendon tangent attachments and rest lengths."""
        body_q = model.body_q
        if body_q is None:
            return

        tendon_start_np = model.tendon_start.numpy()
        guide_body_np = model.tendon_guide_body.numpy()
        guide_offset_np = model.tendon_guide_offset.numpy()
        body_q_np = body_q.numpy()

        att_l = np.zeros((model.tendon_segment_count, 3), dtype=np.float32)
        att_r = np.zeros((model.tendon_segment_count, 3), dtype=np.float32)
        att_l_local = np.zeros((model.tendon_segment_count, 3), dtype=np.float32)
        att_r_local = np.zeros((model.tendon_segment_count, 3), dtype=np.float32)

        seg = 0
        for t in range(model.tendon_count):
            start = tendon_start_np[t]
            end = tendon_start_np[t + 1]
            for i in range(start, end - 1):
                body_l = guide_body_np[i]
                body_r = guide_body_np[i + 1]
                off_l = guide_offset_np[i]
                off_r = guide_offset_np[i + 1]
                att_l[seg] = _transform_point_np(body_q_np[body_l], off_l) if body_l >= 0 else off_l
                att_r[seg] = _transform_point_np(body_q_np[body_r], off_r) if body_r >= 0 else off_r
                att_l_local[seg] = off_l
                att_r_local[seg] = off_r
                seg += 1

        with wp.ScopedDevice(model.device):
            self.tendon_segment_attachment_l = wp.array(att_l, dtype=wp.vec3, device=model.device)
            self.tendon_segment_attachment_r = wp.array(att_r, dtype=wp.vec3, device=model.device)
            self.tendon_segment_attachment_l_local = wp.array(att_l_local, dtype=wp.vec3, device=model.device)
            self.tendon_segment_attachment_r_local = wp.array(att_r_local, dtype=wp.vec3, device=model.device)

        self._prepare_tendon_route(model, initialize=True)

        self._update_tendon_attachments(model, body_q, 0)

        wp.launch(
            kernel=solve_tendon_material,
            dim=model.tendon_count,
            inputs=[
                body_q,
                model.body_qd,
                body_q,
                model.body_com,
                model.tendon_start,
                model.tendon_guide_body,
                model.tendon_guide_type,
                model.tendon_guide_radius,
                self.tendon_guide_wrap_angle,
                model.tendon_guide_offset,
                model.tendon_guide_axis,
                self.tendon_segment_material_length,
                self.tendon_segment_material_length_step,
                self.tendon_segment_route_rest_length,
                self.tendon_segment_stretch,
                self._tendon_extension_start,
                self._tendon_other_rates,
                self.tendon_segment_damping_tension,
                self.tendon_segment_active,
                self.tendon_segment_active_guide_l,
                self.tendon_segment_active_guide_r,
                self.tendon_segment_active_damping,
                self.tendon_guide_active,
                self.tendon_guide_active_step,
                self.tendon_segment_attachment_l,
                self.tendon_segment_attachment_r,
                self.tendon_segment_length,
                self.tendon_segment_attachment_l_local,
                self.tendon_segment_attachment_r_local,
                self.tendon_segment_rolling_delta_l,
                self.tendon_segment_rolling_delta_r,
                self.tendon_guide_cone_seg_l,
                self.tendon_guide_cone_seg_r,
                self.tendon_guide_cap_ratio,
                self.tendon_cone_sweep_count,
                0,
                0.0,
                0,
                0,
                0,
                self._tendon_sweep_budget,
                self.tendon_settle_tol,
                self.tendon_settle_atol,
                0,
                self._tendon_guide_material_transfer,
                self._tendon_material_failure,
                self._tendon_elasticity,
                self._tendon_compliance_floor,
                None,
            ],
            device=model.device,
        )

        att_l_np = self.tendon_segment_attachment_l.numpy()
        att_r_np = self.tendon_segment_attachment_r.numpy()
        rest_np = self.tendon_segment_material_length.numpy()
        for i in range(model.tendon_segment_count):
            if auto_mask[i] and not route_seg_mask[i]:
                rest_np[i] = np.linalg.norm(att_r_np[i] - att_l_np[i])
        self.tendon_segment_material_length = wp.array(rest_np, dtype=float, device=model.device)
        self._snapshot_tendon_step_state()

        wp.launch(
            initialize_tendon_wraps,
            dim=model.tendon_count,
            inputs=[
                body_q,
                model.tendon_start,
                model.tendon_guide_type,
                model.tendon_guide_body,
                model.tendon_guide_offset,
                model.tendon_guide_axis,
                model.tendon_guide_radius,
                model.tendon_guide_orientation,
                model.tendon_guide_flags,
                model.tendon_guide_initial_turns,
                self.tendon_segment_active,
                self.tendon_segment_active_guide_l,
                self.tendon_segment_attachment_l,
                self.tendon_segment_attachment_r,
                self.tendon_segment_material_length,
            ],
            outputs=[self.tendon_guide_wrap_angle, self.tendon_total_cable],
            device=model.device,
        )
        wp.copy(self.tendon_guide_wrap_angle_step, self.tendon_guide_wrap_angle)
        self._tendon_max_material = self.tendon_total_cable.numpy().copy()
        self._validate_tendon_compliance(model.tendon_compliance.numpy(), self._tendon_max_material)

    def _cache_tendon_initial_state(self, model: Model) -> None:
        """Preserve the initialized tendon state for solver resets."""
        self._tendon_fixed_model_values = {
            name: getattr(model, name).numpy().copy() for name in _TENDON_FIXED_MODEL_FIELDS
        }
        self._tendon_authored_rest_length = model.tendon_segment_material_length.numpy().copy()
        tendon_world = model.tendon_world.numpy()
        segment_left_guide = self.tendon_segment_guide_l.numpy()
        tendon_start = model.tendon_start.numpy()
        guide_world = np.repeat(tendon_world, np.diff(tendon_start))

        self._tendon_segment_world = wp.array(guide_world[segment_left_guide], dtype=wp.int32, device=model.device)
        self._tendon_guide_world = wp.array(guide_world, dtype=wp.int32, device=model.device)
        self._tendon_world = wp.array(tendon_world, dtype=wp.int32, device=model.device)
        self._tendon_pose_rebaseline_mask = wp.zeros(model.world_count + 1, dtype=wp.bool, device=model.device)

        counts = self._tendon_fixed_model_values["tendon_guide_wrap_split_count"]
        has_wraps = np.any(counts > 0)
        cuda_direct = self.tendon_material_direct and model.device.is_cuda
        if has_wraps or cuda_direct:
            compliance = model.tendon_compliance.numpy()
        if has_wraps:
            model._set_tendon_wrap_layout(compliance)
            self._wrap_layout = model._tendon_wrap_layout
            self._wrap_configured = np.logical_or.reduceat(counts > 0, tendon_start[:-1])
            self._wrap_resolved = self._wrap_configured & (compliance > 0.0)
            if np.any(self._wrap_resolved):
                self._wrap_material = WrapMaterial(self, guide_world, self._wrap_resolved)
                self._tendon_elasticity.solved_length = self.tendon_segment_length
                self._tendon_elasticity.solved_stretch = self.tendon_segment_stretch
                self._tendon_elasticity.resolved = self._wrap_material.segment_mask

        if cuda_direct:
            kinds = self._tendon_fixed_model_values["tendon_guide_type"]
            sizes = np.diff(tendon_start) - 1
            # The native preparation has no rolling displacement or anchor boundary inside a pinhole chain.
            pinholes = np.add.reduceat(kinds == int(TendonGuideType.PINHOLE), tendon_start[:-1])
            anchors = kinds == int(TendonGuideType.ANCHOR)
            eligible = np.flatnonzero(
                anchors[tendon_start[:-1]]
                & anchors[tendon_start[1:] - 1]
                & (pinholes == sizes - 1)
                & (compliance > 0.0)
                & (sizes >= 5)
                & (sizes <= 32)
            )
            ids = _direct_parallel_ids(eligible, sizes, model.device.sm_count)
            if ids.size:
                self._native_kan_ids = wp.array(ids, dtype=int, device=model.device)
                ordinary = (
                    np.ones(model.tendon_count, dtype=bool) if self._wrap_resolved is None else ~self._wrap_resolved
                )
                ordinary[ids] = False
                others = np.flatnonzero(ordinary)
                self._native_scalar_ids = wp.array(others, dtype=int, device=model.device) if others.size else None
                self._native_kan_ends = model.tendon_start[1:]
                self._native_kan_roots = wp.array(np.arange(model.tendon_segment_count), dtype=int, device=model.device)
                self._native_kan_warm = wp.zeros(model.tendon_count, dtype=int, device=model.device)
                self._tendon_material_workspace.kan_ok = wp.zeros_like(self._native_kan_warm)
                self._tendon_material_workspace.kan_flow = wp.zeros(
                    model.tendon_segment_count, dtype=wp.float64, device=model.device
                )

        for field in (*_TENDON_SEGMENT_STATE_FIELDS, *_TENDON_GUIDE_STATE_FIELDS, *_TENDON_STATE_FIELDS):
            self._tendon_initial_state[field] = wp.clone(getattr(self, field))

    def _reset_tendon_state(self, state: State, world_mask: wp.array[wp.bool] | None) -> None:
        """Restore initialized tendon material and routing state for selected worlds."""
        if self.tendon_segment_material_length is None:
            return

        if self.model._tendon_wrap_layout != self._wrap_layout:
            raise ValueError("Reconstruct the solver after changing the elastic wrap layout")
        if state._tendon_wrap_layout != self._wrap_layout:
            if world_mask is not None:
                raise ValueError("Reset all worlds after changing the elastic wrap layout")
            self.model._allocate_tendon_wrap_state(state)
        if self._wrap_material is not None:
            self._wrap_material.reset(state, world_mask, self.model.world_count, self.model, self._tendon_guide_world)
        groups = (
            (_TENDON_SEGMENT_STATE_FIELDS, self._tendon_segment_world),
            (_TENDON_GUIDE_STATE_FIELDS, self._tendon_guide_world),
            (_TENDON_STATE_FIELDS, self._tendon_world),
        )
        for fields, entity_world in groups:
            for field in fields:
                current = getattr(self, field)
                initial = self._tendon_initial_state[field]
                if world_mask is None:
                    wp.copy(current, initial)
                else:
                    wp.launch(
                        kernel=reset_tendon_state_array,
                        dim=current.shape[0],
                        inputs=[entity_world, world_mask, self.model.world_count, initial],
                        outputs=[current],
                        device=current.device,
                    )

        if world_mask is None:
            self._tendon_pose_rebaseline_mask.fill_(True)
        else:
            wp.launch(
                kernel=mark_tendon_rebaseline_worlds,
                dim=world_mask.shape[0],
                inputs=[world_mask],
                outputs=[self._tendon_pose_rebaseline_mask],
                device=self.model.device,
            )

        for name in _TENDON_HISTORY_FIELDS:
            initial, current = self._tendon_initial_state[name], getattr(state, name)
            if world_mask is None:
                wp.copy(current, initial)
            else:
                if name == "_tendon_material_failure":
                    entity_world = self._tendon_world
                elif name in _TENDON_GUIDE_STATE_FIELDS:
                    entity_world = self._tendon_guide_world
                else:
                    entity_world = self._tendon_segment_world
                wp.launch(
                    reset_tendon_state_array,
                    dim=current.size,
                    inputs=[entity_world, world_mask, self.model.world_count, initial],
                    outputs=[current],
                    device=self.model.device,
                )
        if world_mask is None:
            state._tendon_rebaseline.fill_(True)
            state._tendon_initialized.fill_(True)
        else:
            wp.launch(
                mark_tendon_rebaseline_worlds,
                dim=world_mask.size,
                inputs=[world_mask],
                outputs=[state._tendon_rebaseline],
                device=self.model.device,
            )
            wp.launch(
                mark_tendon_initialized,
                dim=self.model.tendon_count,
                inputs=[self._tendon_world, world_mask, self.model.world_count],
                outputs=[state._tendon_initialized],
                device=self.model.device,
            )
