# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import inspect
from dataclasses import dataclass
from functools import wraps
from typing import Any, ClassVar

import warp as wp

from ...utils.deprecation import warn_deprecation
from ..space import OutputSpace

_COMPUTE_FORCES_DEPRECATION_MSG = (
    "The forces argument of ActuatorControlBase.compute() is deprecated in Newton 1.9; use output instead."
)


def _rename_compute_output(compute: Any, legacy: bool) -> Any:
    """Wrap a control's ``compute`` so ``forces=`` and ``output=`` reach the name it declares."""

    @wraps(compute)
    def wrapper(self: ActuatorControlBase, *args: Any, **kwargs: Any) -> None:
        if "forces" in kwargs:
            if "output" in kwargs:
                raise TypeError("compute() got values for both 'output' and its deprecated name 'forces'")
            warn_deprecation(_COMPUTE_FORCES_DEPRECATION_MSG)
            kwargs["output"] = kwargs.pop("forces")
        if legacy and "output" in kwargs:
            kwargs["forces"] = kwargs.pop("output")
        return compute(self, *args, **kwargs)

    return wrapper


_PREPARE_IMPLICIT_DRIVE_STATE_DEPRECATION_MSG = (
    "The drive_state argument of ActuatorControlBase.prepare_implicit() is deprecated in Newton 1.9; "
    "use control_state instead."
)


def _rename_prepare_implicit_state(prepare_implicit: Any, legacy: bool) -> Any:
    """Wrap a control's ``prepare_implicit`` so ``drive_state=`` and ``control_state=`` reach the name it declares."""

    @wraps(prepare_implicit)
    def wrapper(self: ActuatorControlBase, *args: Any, **kwargs: Any) -> None:
        if "drive_state" in kwargs:
            if "control_state" in kwargs:
                raise TypeError(
                    "prepare_implicit() got values for both 'control_state' and its deprecated name 'drive_state'"
                )
            warn_deprecation(_PREPARE_IMPLICIT_DRIVE_STATE_DEPRECATION_MSG)
            kwargs["control_state"] = kwargs.pop("drive_state")
        if legacy and "control_state" in kwargs:
            kwargs["drive_state"] = kwargs.pop("control_state")
        return prepare_implicit(self, *args, **kwargs)

    return wrapper


def _deprecated_const_effort(owner: str, bias: Any, const_effort: Any) -> Any:
    """Return *bias*, or the value given through its deprecated name ``const_effort``."""
    if const_effort is None:
        return bias
    if bias is not None:
        raise TypeError(f"{owner} got values for both 'bias' and its deprecated name 'const_effort'")
    warn_deprecation(f"The const_effort argument of {owner} is deprecated in Newton 1.9; use bias instead.")
    return const_effort


def _pop_deprecated_const_effort(owner: str, args: dict[str, Any]) -> Any:
    """Remove the deprecated ``const_effort`` key from *args* and return the bias it resolves to."""
    if "const_effort" not in args:
        return args.get("bias", 0.0)
    return _deprecated_const_effort(owner, args.get("bias"), args.pop("const_effort"))


_CONST_EFFORT_ATTRIBUTE_DEPRECATION_MSG = "const_effort is deprecated in Newton 1.9; use bias instead."


def _get_const_effort(self: Any) -> Any:
    warn_deprecation(f"{type(self).__name__}.{_CONST_EFFORT_ATTRIBUTE_DEPRECATION_MSG}")
    return self.bias


def _set_const_effort(self: Any, value: Any) -> None:
    warn_deprecation(f"{type(self).__name__}.{_CONST_EFFORT_ATTRIBUTE_DEPRECATION_MSG}")
    self.bias = value


_const_effort_alias = property(
    _get_const_effort,
    _set_const_effort,
    doc="""Deprecated alias for ``bias``.

    .. deprecated:: 1.9
        Use ``bias`` instead.
    """,
)


@wp.kernel
def _masked_zero_1d(data: wp.array[float], mask: wp.array[wp.bool]):
    i = wp.tid()
    if mask[i]:
        data[i] = 0.0


class ActuatorControlBase:
    """Base class for actuator controls.

    Controls compute actuator output effort from authored control
    parameters, commanded inputs (targets, feedforward), and simulation
    state. The output may still be constrained by one or more
    :class:`~newton.actuators.ClampingBase` objects. DUTY controls require a
    motor; EFFORT controls use effort clamps without an explicit motor model.

    Subclasses must override ``compute`` and ``resolve_arguments``.

    **Validation contract:**  :meth:`resolve_arguments` validates scalar
    parameter values (e.g. ``kp >= 0``) before they are batched into Warp
    arrays.  ``__init__`` receives pre-built arrays and validates shapes
    only — reading back array contents for value checks would force a
    synchronous device-to-host copy on every construction.
    """

    @dataclass
    class State:
        """Base state for controls.

        Subclass this in concrete controls that maintain internal
        state (e.g. integral accumulators, history buffers).
        """

        def reset(self, mask: wp.array[wp.bool] | None = None) -> None:
            """Reset state to initial values.

            Args:
                mask: Boolean mask of length N. ``True`` entries are reset.
                    ``None`` resets all.
            """

    SHARED_PARAMS: ClassVar[set[str]] = set()

    output_space: OutputSpace = OutputSpace.EFFORT
    """Output units; configurable controls may select DUTY when paired with a motor.

    Gains, bias and feedforward must use the selected output units. Selecting
    a space does not convert values or gains.
    """

    custom_inputs: tuple[str, ...] = ()
    """Names of extra caller-provided Control arrays this control reads.

    Set in ``__init__`` when the declaration depends on control configuration.
    :class:`~newton.actuators.Actuator` reads the same-named values from
    ``sim_control`` and passes them to :meth:`compute` as ``custom_inputs``.
    The actuator routes values without validating them; the control owns
    requiredness, fallback behavior, and validation.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls._wrap_prepare_implicit()
        compute = cls.__dict__.get("compute")
        if compute is None:
            return
        legacy = "forces" in inspect.signature(compute).parameters
        if legacy:
            warn_deprecation(
                f"{cls.__name__}.compute() names its output argument 'forces', which is deprecated "
                "in Newton 1.9; rename it to 'output'."
            )
        cls.compute = _rename_compute_output(compute, legacy)

    @classmethod
    def _wrap_prepare_implicit(cls) -> None:
        prepare_implicit = cls.__dict__.get("prepare_implicit")
        if prepare_implicit is None:
            return
        legacy = "drive_state" in inspect.signature(prepare_implicit).parameters
        if legacy:
            warn_deprecation(
                f"{cls.__name__}.prepare_implicit() names its state argument 'drive_state', which is deprecated "
                "in Newton 1.9; rename it to 'control_state'."
            )
        cls.prepare_implicit = _rename_prepare_implicit_state(prepare_implicit, legacy)

    @classmethod
    def resolve_arguments(cls, args: dict[str, Any]) -> dict[str, Any]:
        """Resolve user-provided arguments with defaults.

        Args:
            args: User-provided arguments.

        Returns:
            Complete arguments with defaults filled in.
        """
        raise NotImplementedError(f"{cls.__name__} must implement resolve_arguments")

    def finalize(self, device: wp.Device, num_actuators: int, requires_grad: bool = False) -> None:
        """Called by :class:`Actuator` after construction to set up device-specific resources.

        Override in subclasses that need to place tensors or networks
        on a specific device, or pre-compute index tensors.

        Args:
            device: Warp device to use.
            num_actuators: Number of actuators this control manages.
            requires_grad: Allocate internal and state arrays with gradient
                support. Passed only to overrides that accept it.
        """
        pass

    def compute(
        self,
        positions: wp.array[float],
        velocities: wp.array[float],
        target_pos: wp.array[float],
        target_vel: wp.array[float],
        feedforward: wp.array[float] | None,
        pos_indices: wp.array[wp.uint32],
        vel_indices: wp.array[wp.uint32],
        target_pos_indices: wp.array[wp.uint32],
        target_vel_indices: wp.array[wp.uint32],
        output: wp.array[float],
        state: ActuatorControlBase.State | None,
        dt: float,
        device: wp.Device | None = None,
        *,
        custom_inputs: dict[str, Any] | None = None,
    ) -> None:
        """Compute the control output and write it to ``output[i]``.

        Args:
            positions: Actuator positions [m or rad], see
                :meth:`TransmissionBase.compute_state <newton.actuators.TransmissionBase.compute_state>`.
            velocities: Actuator velocities [m/s or rad/s], measured by the
                sensor if the actuator has one.
            target_pos: Target positions [m or rad].
            target_vel: Target velocities [m/s or rad/s].
            feedforward: Feedforward effort [N or N·m] (may be ``None``).
            pos_indices: Index of each actuator into *positions*.
            vel_indices: Index of each actuator into *velocities*.
            target_pos_indices: Indices into *target_pos*.
            target_vel_indices: Indices into *target_vel* and *feedforward*.
            output: Buffer to write the control output to: the effort
                [N or N·m], or dimensionless duty according to output_space. Shape
                ``(N,)``.
            state: Control state (``None`` if stateless).
            dt: Timestep [s].
            device: Warp device for kernel launches.
            custom_inputs: Arrays for the names this control lists in
                :attr:`custom_inputs`, keyed by attribute name. Values are
                passed without validation and may be ``None`` when absent.
                Empty when the control names none.

        .. deprecated:: 1.9
            The argument name ``forces``; use ``output``. Subclasses that
            still name it ``forces`` keep working.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement compute")

    evaluate_force: ClassVar[wp.Function | None] = None
    """``@wp.func`` form of this control's force law, called inside the
    implicit solve kernel (see :meth:`Actuator.set_effort_mode_implicit`).
    ``None`` means the control does not support implicit actuation.

    Required signature (``float64``)::

        evaluate_force(q, qd, target_q, target_qd, feedforward,
                       params: wp.array2d[float], i: int) -> wp.float64

    ``params[i]`` holds the control's parameters for actuator slot ``i``;
    see :meth:`bind_params`.
    """

    def bind_params(self) -> wp.array2d[float] | None:
        """Build the per-actuator parameter pack and wire attributes to it.

        Called once when the implicit effort mode is installed. Override to:

        1. Pack the control's parameters into a contiguous
           ``(num_actuators, P)`` array — row ``i`` for actuator slot ``i``,
           layout matching :attr:`evaluate_force`.
        2. Re-point the control's parameter arrays (e.g. ``kp``) at columns
           of the pack so later writes stay visible.

        ``None`` (the default) means the control does not support implicit
        actuation.
        """
        return None

    def prepare_implicit(
        self,
        positions: wp.array[float],
        velocities: wp.array[float],
        target_pos: wp.array[float],
        target_vel: wp.array[float],
        pos_indices: wp.array[wp.uint32],
        vel_indices: wp.array[wp.uint32],
        target_pos_indices: wp.array[wp.uint32],
        target_vel_indices: wp.array[wp.uint32],
        control_state: ActuatorControlBase.State | None,
        dt: float,
        inv_mass: wp.array[float] | None = None,
        device: wp.Device | None = None,
        *,
        custom_inputs: dict[str, Any] | None = None,
    ) -> None:
        """Refresh the parameter pack before an implicit solve step.

        Called by the implicit effort mode once per step, before the solve
        kernel. Controls whose :attr:`evaluate_force` law needs per-step
        preparation (e.g. a neural network linearized about the current
        state) override this to rewrite the pack built by :meth:`bind_params`
        in place. The default is a no-op — parameter-static laws like PD need
        nothing here.

        ``custom_inputs`` carries the same arrays as the matching argument of
        :meth:`compute`.
        """

    def is_stateful(self) -> bool:
        """Return True if this control maintains internal state."""
        raise NotImplementedError(f"{type(self).__name__} must implement is_stateful")

    def is_graphable(self) -> bool:
        """Return True if compute() can be captured in a CUDA graph."""
        raise NotImplementedError(f"{type(self).__name__} must implement is_graphable")

    def state(self, num_actuators: int, device: wp.Device) -> ActuatorControlBase.State | None:
        """Create and return a new state object, or None if stateless."""
        return None

    def update_state(
        self,
        current_state: ActuatorControlBase.State,
        next_state: ActuatorControlBase.State,
    ) -> None:
        """Advance internal state after a compute step.

        Args:
            current_state: Current control state.
            next_state: Next control state to write.
        """
        pass


ActuatorControlBase._wrap_prepare_implicit()
