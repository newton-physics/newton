# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import enum
import logging
import re
import threading
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from newton._src.usd._plugins import ACTUATOR_ENTRY_POINT_GROUP, actuator_entry_points, check_requirement
from newton._src.usd.utils import _resolve_asset_path, get_applied_api_schemas

from ..exceptions import NewtonDeprecationWarning, NewtonWarning
from ..utils.deprecation import warn_deprecation
from .clamping import (
    ClampingBase,
    ClampingCurrentDuty,
    ClampingEffortSpeed,
    ClampingMaxEffort,
    ClampingPositionBased,
)
from .command_interfaces import CommandInterfaceBase
from .command_interfaces.command_interface_delay import CommandInterfaceDelay
from .controls import (
    ActuatorControlBase,
    ActuatorControlNeuralGRU,
    ActuatorControlNeuralLSTM,
    ActuatorControlNeuralMLP,
    ActuatorControlPD,
    ActuatorControlPID,
)
from .motor_dc import MotorDC
from .power_supplies import PowerSupplyBase, PowerSupplyBattery, PowerSupplyDCSource
from .sensors import ActuatorSensorBase
from .space import OutputSpace, _validate_spaces
from .utils import _ALLOW_UNSAFE_TORCH_CHECKPOINTS_DEPRECATION_MSG, _looks_like_torch_checkpoint, load_metadata

logger = logging.getLogger(__name__)

_COMPONENT_KIND_DEPRECATED_MEMBERS = {
    "DELAY": "COMMAND_INTERFACE",
    "DRIVE": "CONTROL",
}
_COMPONENT_KIND_DEPRECATED_VALUES = {
    "delay": "COMMAND_INTERFACE",
    "drive": "CONTROL",
}
_DRIVE_CLASS_DEPRECATION_MSG = (
    "ActuatorParsed.drive_class is deprecated in Newton 1.9; use ActuatorParsed.control_class instead."
)
_DRIVE_KWARGS_DEPRECATION_MSG = (
    "ActuatorParsed.drive_kwargs is deprecated in Newton 1.9; use ActuatorParsed.control_kwargs instead."
)


def _warn_component_kind_deprecated(name: str, replacement: str, stacklevel: int = 3) -> None:
    warnings.warn(
        f"ComponentKind.{name} is deprecated in Newton 1.9; use ComponentKind.{replacement} instead.",
        NewtonDeprecationWarning,
        stacklevel=stacklevel,
    )


class _ComponentKindMeta(enum.EnumMeta):
    """Provide warning-producing compatibility members for ``DELAY`` and ``DRIVE``."""

    def __getattr__(cls, name: str):
        replacement = _COMPONENT_KIND_DEPRECATED_MEMBERS.get(name)
        if replacement is not None:
            _warn_component_kind_deprecated(name, replacement)
            return cls[replacement]
        raise AttributeError(f"type object {cls.__name__!r} has no attribute {name!r}")

    def __getitem__(cls, name: str):
        replacement = _COMPONENT_KIND_DEPRECATED_MEMBERS.get(name)
        if replacement is not None:
            _warn_component_kind_deprecated(name, replacement)
            return super().__getitem__(replacement)
        return super().__getitem__(name)


class ComponentKind(enum.Enum, metaclass=_ComponentKindMeta):
    """Classification of actuator component schemas."""

    CONTROL = "control"
    CLAMPING = "clamping"
    COMMAND_INTERFACE = "command_interface"
    SENSOR = "sensor"
    MOTOR = "motor"

    @classmethod
    def _missing_(cls, value: object):
        replacement = _COMPONENT_KIND_DEPRECATED_VALUES.get(value) if isinstance(value, str) else None
        if replacement is not None:
            _warn_component_kind_deprecated(value.upper(), replacement, stacklevel=5)
            return cls[replacement]
        return None


@dataclass(init=False)
class ActuatorParsed:
    """Result of parsing a USD actuator prim.

    Each detected API schema produces a (class, kwargs) entry.
    The control is separated out; everything else goes into
    component_specs (sensor, command interface, clamping, motor, etc.).
    """

    control_class: type[ActuatorControlBase]
    control_kwargs: dict[str, Any] = field(default_factory=dict)
    component_specs: list[
        tuple[type[ClampingBase | ActuatorSensorBase | CommandInterfaceBase | MotorDC], dict[str, Any]]
    ] = field(default_factory=list)
    target_path: str = ""
    """Joint target path (USD prim path of the driven joint)."""
    power_supply_path: str | None = None
    """USD prim path of the power supply the motor draws from (``newton:powerSupply``), or ``None``."""

    def __init__(
        self,
        control_class: type[ActuatorControlBase] | None = None,
        control_kwargs: dict[str, Any] | None = None,
        component_specs: list[tuple[type, dict[str, Any]]] | None = None,
        target_path: str = "",
        *,
        power_supply_path: str | None = None,
        drive_class: type[ActuatorControlBase] | None = None,
        drive_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Initialize a parsed actuator specification.

        Args:
            control_class: Control class of the actuator.
            control_kwargs: Keyword arguments for *control_class*.
            component_specs: ``(class, kwargs)`` entries of the other components.
            target_path: Joint target path (USD prim path of the driven joint).
            power_supply_path: USD prim path of the power supply the motor
                draws from, or ``None``.
            drive_class: Deprecated in Newton 1.9; use *control_class*.
            drive_kwargs: Deprecated in Newton 1.9; use *control_kwargs*.
        """
        if drive_class is not None:
            if control_class is not None:
                raise TypeError("Specify only one of 'control_class' and deprecated 'drive_class'.")
            warnings.warn(_DRIVE_CLASS_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
            control_class = drive_class
        if drive_kwargs is not None:
            if control_kwargs is not None:
                raise TypeError("Specify only one of 'control_kwargs' and deprecated 'drive_kwargs'.")
            warnings.warn(_DRIVE_KWARGS_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
            control_kwargs = drive_kwargs
        if control_class is None:
            raise TypeError("ActuatorParsed() missing required argument: 'control_class'")
        self.control_class = control_class
        self.control_kwargs = control_kwargs if control_kwargs is not None else {}
        self.component_specs = component_specs if component_specs is not None else []
        self.target_path = target_path
        self.power_supply_path = power_supply_path

    @property
    def drive_class(self) -> type[ActuatorControlBase]:
        """Deprecated alias for :attr:`control_class`.

        .. deprecated:: 1.9
            Use :attr:`control_class` instead.
        """
        warnings.warn(_DRIVE_CLASS_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
        return self.control_class

    @drive_class.setter
    def drive_class(self, value: type[ActuatorControlBase]) -> None:
        warnings.warn(_DRIVE_CLASS_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
        self.control_class = value

    @property
    def drive_kwargs(self) -> dict[str, Any]:
        """Deprecated alias for :attr:`control_kwargs`.

        .. deprecated:: 1.9
            Use :attr:`control_kwargs` instead.
        """
        warnings.warn(_DRIVE_KWARGS_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
        return self.control_kwargs

    @drive_kwargs.setter
    def drive_kwargs(self, value: dict[str, Any]) -> None:
        warnings.warn(_DRIVE_KWARGS_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
        self.control_kwargs = value


_CAMEL_RE = re.compile(r"(?<=[a-z0-9])([A-Z])")


def _camel_to_snake(name: str) -> str:
    """Convert a camelCase name to snake_case."""
    return _CAMEL_RE.sub(r"_\1", name).lower()


def _is_registered_schema(schema_name: str) -> bool:
    from pxr import Usd

    return Usd.SchemaRegistry().FindAppliedAPIPrimDefinition(schema_name) is not None


def _read_schema_attrs(prim, schema_name: str) -> dict[str, Any]:
    """Return authored ``newton:`` attributes for *schema_name* as snake_case kwargs.

    Filters to properties defined by *schema_name* when the schema is registered.
    Falls back to all authored ``newton:`` attributes when the plugin is not loaded.

    Returns:
        Authored attribute values keyed by snake_case name; unset attributes omitted.
    """
    from pxr import Usd

    defn = Usd.SchemaRegistry().FindAppliedAPIPrimDefinition(schema_name)
    return _read_authored_attrs(prim, set(defn.GetPropertyNames()) if defn is not None else None)


def _read_authored_attrs(prim, schema_props: set[str] | None) -> dict[str, Any]:
    """Return the authored attributes in *schema_props*, or all ``newton:`` attributes for ``None``, as snake_case kwargs.

    The keyword of an attribute is its name without the first namespace, e.g. ``kpVel`` of
    ``custom:kpVel``, so schemas of other packages may use their own namespace.
    """
    from pxr import Sdf, Usd

    kwargs: dict[str, Any] = {}
    props = prim.GetAuthoredPropertiesInNamespace("newton") if schema_props is None else prim.GetAuthoredProperties()
    for prop in props:
        if not isinstance(prop, Usd.Attribute):
            continue
        if schema_props is not None and prop.GetName() not in schema_props:
            continue
        if not prop.IsValid() or not prop.HasAuthoredValue():
            continue
        camel = prop.GetName().split(":", 1)[-1]
        val = prop.Get()
        if isinstance(val, Sdf.AssetPath):
            val = _resolve_asset_path(val, prim, prop)
        kwargs[_camel_to_snake(camel)] = val
    return kwargs


@dataclass
class _SchemaEntry:
    """Maps a USD API schema to a runtime component class."""

    component_class: type | Callable[[dict[str, Any]], type]
    """Concrete class, or a callable that receives the parsed kwargs and
    returns the concrete class (e.g. for neural controls that pick
    MLP, LSTM, or GRU at parse time).  The callable may also validate kwargs
    and raise :class:`ValueError`.
    """
    kind: ComponentKind


_NEURAL_CONTROL_TYPES: dict[str, type[ActuatorControlBase]] = {
    "gru": ActuatorControlNeuralGRU,
    "mlp": ActuatorControlNeuralMLP,
    "lstm": ActuatorControlNeuralLSTM,
}


def _resolve_neural_control(kwargs: dict[str, Any]) -> type[ActuatorControlBase]:
    """Validate neural-control kwargs and return the concrete control class.

    Inspects the checkpoint's ``model_type`` metadata to choose between
    :class:`ActuatorControlNeuralGRU`, :class:`ActuatorControlNeuralMLP`, or
    :class:`ActuatorControlNeuralLSTM`.

    Raises:
        ValueError: If ``model_path`` is empty or the checkpoint's
            ``model_type`` metadata is missing / not recognised.
    """
    model_path = kwargs.get("model_path")
    if not model_path:
        raise ValueError("NewtonNeuralControlAPI requires a non-empty newton:modelPath attribute")

    metadata = load_metadata(model_path)

    model_type = metadata.get("model_type")
    if model_type is None:
        raise ValueError(
            f"Checkpoint at '{model_path}' is missing 'model_type' in metadata; "
            f"expected one of {sorted(_NEURAL_CONTROL_TYPES)}"
        )
    resolved_cls = _NEURAL_CONTROL_TYPES.get(model_type)
    if resolved_cls is None:
        raise ValueError(
            f"Unsupported model_type '{model_type}' in checkpoint metadata "
            f"at '{model_path}'; expected one of {sorted(_NEURAL_CONTROL_TYPES)}"
        )
    return resolved_cls


def _get_requirements(prim) -> list[str]:
    """Return the packages an actuator prim requires, authored as ``customData`` ``newton:requires``."""
    requirements = prim.GetCustomDataByKey("newton:requires")
    if requirements is None:
        return []
    return [requirements] if isinstance(requirements, str) else [str(r) for r in requirements]


def _check_requirements(prim, unknown_schemas: list[str]) -> None:
    """Raise if a package the prim requires is outdated, or missing while some of its schemas are unknown."""
    problems = []
    requirements = _get_requirements(prim)
    for requirement in requirements:
        installed, problem = check_requirement(requirement)
        if problem is not None and (installed or unknown_schemas):
            problems.append(problem)
    if unknown_schemas and requirements and not problems:
        raise ValueError(
            f"Actuator prim '{prim.GetPath()}' applies {unknown_schemas}, which neither Newton nor a loaded package provides, "
            f"although the required packages {requirements} are installed; see the logged errors of the actuator packages"
        )
    if problems:
        unknown = f" applies {unknown_schemas}, which no loaded package provides, and" if unknown_schemas else ""
        raise ValueError(f"Actuator prim '{prim.GetPath()}'{unknown} " + "; ".join(problems))
    unknown_schemas = [schema for schema in unknown_schemas if not _is_registered_schema(schema.split(":", 1)[0])]
    if unknown_schemas:
        logger.warning(
            "Actuator prim '%s' applies unknown schemas %s, which are ignored; install the package that provides "
            "them, or author customData 'newton:requires' to name it",
            prim.GetPath(),
            unknown_schemas,
        )


def _check_unread_attributes(prim, schemas: list[str]) -> None:
    """Raise if *schemas* lack a USD schema definition and the prim authors attributes only such a definition would read.

    Without a definition only ``newton:`` attributes are read, so the parameters of a schema in its own
    namespace would be silently dropped.
    """
    from pxr import Usd

    if not schemas:
        return
    registry = Usd.SchemaRegistry()
    known: set[str] = set()
    for schema in get_applied_api_schemas(prim):
        definition = registry.FindAppliedAPIPrimDefinition(schema)
        if definition is not None:
            known.update(definition.GetPropertyNames())
    unread = sorted(
        prop.GetName()
        for prop in prim.GetAuthoredAttributes()
        if ":" in prop.GetName() and not prop.GetName().startswith("newton:") and prop.GetName() not in known
    )
    if not unread:
        return
    message = (
        f"Actuator prim '{prim.GetPath()}' authors {unread}, which are not read because the USD schemas {schemas} "
        "were not registered with USD before the first stage was opened; install the package that provides them "
        "and import newton before opening any stage"
    )
    if not _get_requirements(prim):
        logger.warning(message)
        return
    raise ValueError(message)


def _get_relationship_targets(prim, name: str) -> list[str]:
    """Get relationship target paths from a USD prim."""
    rel = prim.GetRelationship(name)
    if not rel:
        return []
    return [str(t) for t in rel.GetTargets()]


def _parse_power_supply_prim(prim) -> tuple[type[PowerSupplyBase], dict[str, Any]] | None:
    """Return the power supply class of *prim* and its authored parameters, or ``None`` if it is no power supply.

    Raises:
        ValueError: *prim* is a ``NewtonPowerSupply`` of an unsupported type.
    """
    from pxr import Usd

    type_name = prim.GetTypeName()
    power_supply_class = _POWER_SUPPLY_REGISTRY.get(type_name)
    if power_supply_class is None:
        if prim.IsA(SchemaNames.POWER_SUPPLY):
            raise ValueError(
                f"Power supply prim '{prim.GetPath()}' has unsupported type '{type_name}'; "
                f"expected one of {sorted(_POWER_SUPPLY_REGISTRY)}"
            )
        return None
    defn = Usd.SchemaRegistry().FindConcretePrimDefinition(type_name)
    kwargs = _read_authored_attrs(prim, set(defn.GetPropertyNames()) if defn is not None else None)
    return power_supply_class, {_POWER_SUPPLY_PARAM_NAMES.get(name, name): value for name, value in kwargs.items()}


class SchemaNames:
    """Canonical USD tokens from ``newton-usd-schemas``"""

    ACTUATOR = "NewtonActuator"

    PD_CONTROL = "NewtonPDControlAPI"
    PID_CONTROL = "NewtonPIDControlAPI"
    NEURAL_CONTROL = "NewtonNeuralControlAPI"

    MAX_EFFORT_CLAMPING = "NewtonMaxEffortClampingAPI"
    EFFORT_SPEED_CLAMPING = "NewtonEffortSpeedClampingAPI"
    DC_MOTOR_CLAMPING = "NewtonDCMotorClampingAPI"
    """Deprecated in newton-usd-schemas 0.9.0; use :attr:`EFFORT_SPEED_CLAMPING`."""
    POSITION_BASED_CLAMPING = "NewtonPositionBasedClampingAPI"
    CURRENT_DUTY_CLAMPING = "NewtonCurrentDutyClampingAPI"

    DC_MOTOR = "NewtonDCMotorAPI"

    DELAY = "NewtonActuatorDelayAPI"

    POWER_SUPPLY = "NewtonPowerSupply"
    DC_SOURCE = "NewtonDCSource"
    BATTERY = "NewtonBattery"


_SCHEMA_REGISTRY: dict[str, _SchemaEntry] = {
    SchemaNames.PD_CONTROL: _SchemaEntry(ActuatorControlPD, ComponentKind.CONTROL),
    SchemaNames.PID_CONTROL: _SchemaEntry(ActuatorControlPID, ComponentKind.CONTROL),
    SchemaNames.NEURAL_CONTROL: _SchemaEntry(_resolve_neural_control, ComponentKind.CONTROL),
    SchemaNames.MAX_EFFORT_CLAMPING: _SchemaEntry(ClampingMaxEffort, ComponentKind.CLAMPING),
    SchemaNames.EFFORT_SPEED_CLAMPING: _SchemaEntry(ClampingEffortSpeed, ComponentKind.CLAMPING),
    SchemaNames.DC_MOTOR_CLAMPING: _SchemaEntry(ClampingEffortSpeed, ComponentKind.CLAMPING),
    SchemaNames.POSITION_BASED_CLAMPING: _SchemaEntry(ClampingPositionBased, ComponentKind.CLAMPING),
    SchemaNames.CURRENT_DUTY_CLAMPING: _SchemaEntry(ClampingCurrentDuty, ComponentKind.CLAMPING),
    SchemaNames.DC_MOTOR: _SchemaEntry(MotorDC, ComponentKind.MOTOR),
    SchemaNames.DELAY: _SchemaEntry(CommandInterfaceDelay, ComponentKind.COMMAND_INTERFACE),
}

_BASE_SCHEMAS = {
    "NewtonActuatorControlBaseAPI",
    "NewtonActuatorClampingBaseAPI",
    "NewtonActuatorMotorBaseAPI",
}

_NEWTON_SCHEMAS = {
    value for name, value in vars(SchemaNames).items() if not name.startswith("_") and isinstance(value, str)
} | _BASE_SCHEMAS

_POWER_SUPPLY_REGISTRY: dict[str, type[PowerSupplyBase]] = {
    SchemaNames.DC_SOURCE: PowerSupplyDCSource,
    SchemaNames.BATTERY: PowerSupplyBattery,
}


_actuator_plugins = {"loaded": False}
_actuator_plugins_lock = threading.RLock()


def _load_actuator_plugins() -> None:
    """Register the components of the installed actuator packages, once.

    Calls the function each entry point of the ``newton.actuators`` group names. A package that
    fails to load is skipped and logged.
    """
    with _actuator_plugins_lock:
        if _actuator_plugins["loaded"]:
            return
        _actuator_plugins["loaded"] = True
        for entry_point in actuator_entry_points():
            registry = dict(_SCHEMA_REGISTRY)
            try:
                entry_point.load()()
            except Exception as exc:
                _SCHEMA_REGISTRY.clear()
                _SCHEMA_REGISTRY.update(registry)
                logger.error(
                    "Failed to load actuator package %r of entry point %r in group %r: %s",
                    entry_point.value,
                    entry_point.name,
                    ACTUATOR_ENTRY_POINT_GROUP,
                    exc,
                )


_POWER_SUPPLY_PARAM_NAMES = {
    "open_circuit_voltage": "ocv_voltage",
    "state_of_charge_breakpoints": "ocv_state_of_charge",
}

_BIAS_SCHEMAS = {SchemaNames.PD_CONTROL, SchemaNames.PID_CONTROL}


def get_actuator_schemas(*, kind: ComponentKind | None = None) -> tuple[str, ...]:
    """Return the USD API schema tokens understood by the actuator parser.

    The sorted tuple is a snapshot: subsequent calls include components added or replaced
    through :func:`register_actuator_component`. Query this registry rather than maintaining
    an application's own list of supported actuator schemas.

    Args:
        kind: Restrict results to components registered with this kind. When None, include
            all registered components and the base API schemas recognized by the parser.

    Returns:
        Known schema tokens, sorted by name. Base APIs are omitted when filtering by kind.

    Raises:
        TypeError: If kind is neither a ComponentKind nor None.
    """
    if kind is not None and not isinstance(kind, ComponentKind):
        raise TypeError("kind must be a ComponentKind or None.")
    _load_actuator_plugins()
    if kind is None:
        return tuple(sorted(_SCHEMA_REGISTRY.keys() | _BASE_SCHEMAS))
    return tuple(sorted(schema for schema, entry in _SCHEMA_REGISTRY.items() if entry.kind is kind))


def register_actuator_component(
    schema_name: str,
    component_class: type | Callable[[dict[str, Any]], type],
    kind: ComponentKind,
) -> None:
    """Register a USD API schema for actuator parsing.

    Args:
        schema_name: USD API schema token (e.g. ``"MyCustomControlAPI"``).
            Must be registered with :class:`pxr.Usd.SchemaRegistry`.
        component_class: Concrete class, or a callable that receives
            the parsed kwargs dict and returns the concrete class.
            A callable may also validate kwargs and raise
            :class:`ValueError`.
        kind: Whether this schema is a control, clamping, command interface, sensor, etc.

    If *schema_name* is already registered with another class or kind, a
    warning is emitted and the existing entry is overwritten, also entries of
    installed actuator packages.
    """
    _load_actuator_plugins()
    entry = _SchemaEntry(component_class=component_class, kind=kind)
    if _SCHEMA_REGISTRY.get(schema_name) == entry:
        return
    if schema_name in _SCHEMA_REGISTRY:
        warnings.warn(
            f"Actuator schema {schema_name!r} is already registered; overwriting",
            NewtonWarning,
            stacklevel=2,
        )
    _SCHEMA_REGISTRY[schema_name] = entry


def parse_actuator_prim(prim, *, allow_unsafe_torch_checkpoints: bool = False) -> ActuatorParsed | None:
    """Parse a USD Actuator prim into a composed actuator specification.

    Each detected schema directly maps to a component class with its
    extracted params. A joint parameter of a sensor (see
    :attr:`~newton.actuators.ActuatorSensorBase.JOINT_PARAMS`) is read from
    the relationship of the same name, e.g. ``newton:outputJoint`` for
    ``output_joint``. A motor's ``newton:powerSupply`` target is reported
    as :attr:`ActuatorParsed.power_supply_path`, and the motor's keyword
    arguments then have ``use_power_supply=True``. The deprecated
    ``newton:constEffort`` is read as ``bias`` when ``newton:bias`` is not
    authored. Returns ``None`` if the prim is not a ``NewtonActuator``.

    Args:
        prim: USD prim to parse.
        allow_unsafe_torch_checkpoints: Allow ``newton:modelPath`` to reference
            a Torch checkpoint. Only use this for trusted USD assets and
            checkpoints: ``torch.export.load`` may execute code during model
            finalization. Defaults to ``False``.

            .. deprecated:: 1.8
                Torch checkpoints are deprecated; export the network to ONNX.

    Raises:
        ValueError: If the prim is a ``NewtonActuator`` but:
            - has no authored ``newton:targets`` relationship,
            - the target prim does not exist or is not a
              ``PhysicsRevoluteJoint`` / ``PhysicsPrismaticJoint``,
            - has multiple control, sensor or motor schemas applied,
            - applies both ``NewtonEffortSpeedClampingAPI`` and the
              deprecated ``NewtonDCMotorClampingAPI``,
            - has several targets in a joint relationship of a component,
              e.g. ``newton:outputJoint``,
            - has no control schema,
            - has a ``NewtonNeuralControlAPI`` with an unsupported model or an
              unapproved Torch checkpoint,
            - has a motor with missing or invalid parameters, or a
              ``newton:powerSupply`` relationship without a motor or to a prim
              that is not a ``NewtonDCSource`` or ``NewtonBattery``, or
            - combines ``newton:outputSpace``, clamping and motor in a way
              that does not match one modeling path: an ``"effort"`` control
              with effort clamping and no motor, or a ``"duty"`` control with
              duty clamping and a motor.
    """
    if allow_unsafe_torch_checkpoints:
        warn_deprecation(_ALLOW_UNSAFE_TORCH_CHECKPOINTS_DEPRECATION_MSG)
    return _parse_actuator_prim(prim, allow_unsafe_torch_checkpoints)


def _parse_actuator_prim(prim, allow_unsafe_torch_checkpoints: bool) -> ActuatorParsed | None:
    """Parse a USD Actuator prim like :func:`parse_actuator_prim`, without the deprecation warning."""
    if prim.GetTypeName() != SchemaNames.ACTUATOR:
        return None
    _load_actuator_plugins()

    target_paths = _get_relationship_targets(prim, "newton:targets")
    if not target_paths:
        raise ValueError(
            f"Actuator prim '{prim.GetPath()}' has no authored 'newton:targets' relationship; "
            f"deactivate the prim instead of leaving the target empty"
        )
    if len(target_paths) > 1:
        warnings.warn(
            f"Actuator prim {prim.GetPath()} has {len(target_paths)} targets; "
            f"only the first is used, additional targets are ignored",
            NewtonWarning,
            stacklevel=2,
        )
        target_paths = target_paths[:1]

    _SUPPORTED_JOINT_TYPES = {"PhysicsRevoluteJoint", "PhysicsPrismaticJoint"}
    stage = prim.GetStage()
    target_prim = stage.GetPrimAtPath(target_paths[0]) if stage else None
    if target_prim is None or not target_prim.IsValid():
        raise ValueError(
            f"Actuator prim '{prim.GetPath()}' targets '{target_paths[0]}' which does not exist on the stage"
        )
    target_type = target_prim.GetTypeName()
    if target_type not in _SUPPORTED_JOINT_TYPES:
        raise ValueError(
            f"Actuator prim '{prim.GetPath()}' targets '{target_paths[0]}' "
            f"of type '{target_type}'; only {sorted(_SUPPORTED_JOINT_TYPES)} "
            f"are supported"
        )

    applied_schemas = get_applied_api_schemas(prim)
    if SchemaNames.EFFORT_SPEED_CLAMPING in applied_schemas and SchemaNames.DC_MOTOR_CLAMPING in applied_schemas:
        raise ValueError(
            f"Actuator prim '{prim.GetPath()}' applies both {SchemaNames.EFFORT_SPEED_CLAMPING} and the deprecated "
            f"{SchemaNames.DC_MOTOR_CLAMPING}; apply only {SchemaNames.EFFORT_SPEED_CLAMPING}"
        )

    _check_requirements(
        prim,
        [schema for schema in applied_schemas if schema not in _SCHEMA_REGISTRY and schema not in _NEWTON_SCHEMAS],
    )

    control_class = None
    control_kwargs: dict[str, Any] = {}
    control_schema_registered = True
    component_specs: list[tuple[type, dict[str, Any]]] = []
    clamping_classes: list[type] = []
    sensor_class: type | None = None
    motor_class: type | None = None
    motor_kwargs: dict[str, Any] | None = None
    detected: list[str] = []

    for schema_name in applied_schemas:
        entry = _SCHEMA_REGISTRY.get(schema_name)
        if entry is None:
            if schema_name.startswith("Newton") and schema_name not in _BASE_SCHEMAS:
                warnings.warn(
                    f"Actuator prim '{prim.GetPath()}' has unknown actuator schema '{schema_name}'; it is ignored",
                    NewtonWarning,
                    stacklevel=2,
                )
            continue
        detected.append(schema_name)

        kwargs = _read_schema_attrs(prim, schema_name)
        if schema_name in _BIAS_SCHEMAS and "const_effort" in kwargs:
            const_effort = kwargs.pop("const_effort")
            if "bias" not in kwargs:
                warn_deprecation(
                    f"Actuator prim '{prim.GetPath()}' authors newton:constEffort, which is deprecated in "
                    "newton-usd-schemas 0.9.0; author newton:bias instead."
                )
                kwargs["bias"] = const_effort
        if schema_name == SchemaNames.DELAY:
            kwargs.setdefault("delay_steps", 1)
        if schema_name == SchemaNames.DC_MOTOR_CLAMPING:
            warn_deprecation(
                f"Actuator prim '{prim.GetPath()}' applies {SchemaNames.DC_MOTOR_CLAMPING}, which is deprecated in "
                f"newton-usd-schemas 0.9.0; apply {SchemaNames.EFFORT_SPEED_CLAMPING} instead."
            )
        if (
            schema_name == SchemaNames.NEURAL_CONTROL
            and not allow_unsafe_torch_checkpoints
            and _looks_like_torch_checkpoint(kwargs.get("model_path") or "")
        ):
            raise ValueError(
                f"Actuator prim '{prim.GetPath()}' references a Torch checkpoint via newton:modelPath; "
                "export the network to ONNX (.onnx), or pass the deprecated allow_unsafe_torch_checkpoints=True "
                "only for trusted USD assets and checkpoints"
            )

        if isinstance(entry.component_class, type):
            cls = entry.component_class
        else:
            try:
                cls = entry.component_class(kwargs)
            except ValueError as exc:
                raise ValueError(f"Actuator prim '{prim.GetPath()}': {exc}") from None

        for name in getattr(cls, "JOINT_PARAMS", ()):
            head, *rest = name.split("_")
            relationship = "newton:" + head + "".join(part.title() for part in rest)
            targets = _get_relationship_targets(prim, relationship)
            if len(targets) > 1:
                raise ValueError(
                    f"Actuator prim '{prim.GetPath()}': '{relationship}' must have one target, got {len(targets)}"
                )
            if targets:
                kwargs[name] = targets[0]

        if entry.kind is ComponentKind.CONTROL:
            if control_class is not None:
                raise ValueError(
                    f"Actuator prim '{prim.GetPath()}' has multiple controls: {control_class.__name__} and {cls.__name__}"
                )
            control_class = cls
            control_kwargs = kwargs
            control_schema_registered = _is_registered_schema(schema_name)
        else:
            if entry.kind is ComponentKind.SENSOR:
                if sensor_class is not None:
                    raise ValueError(
                        f"Actuator prim '{prim.GetPath()}' has multiple sensors: "
                        f"{sensor_class.__name__} and {cls.__name__}"
                    )
                sensor_class = cls
            elif entry.kind is ComponentKind.MOTOR:
                if motor_class is not None:
                    raise ValueError(
                        f"Actuator prim '{prim.GetPath()}' has multiple motors: "
                        f"{motor_class.__name__} and {cls.__name__}"
                    )
                motor_class = cls
                motor_kwargs = kwargs
            elif entry.kind is ComponentKind.CLAMPING:
                clamping_classes.append(cls)
            component_specs.append((cls, kwargs))

    _check_unread_attributes(
        prim, [schema for schema in detected if schema not in _NEWTON_SCHEMAS and not _is_registered_schema(schema)]
    )

    if control_class is None:
        raise ValueError(
            f"Actuator prim '{prim.GetPath()}' has no control schema (detected schemas: {detected}, "
            f"applied schemas: {applied_schemas})"
        )

    power_supply_paths = _get_relationship_targets(prim, "newton:powerSupply")
    power_supply_path = None
    if power_supply_paths:
        if motor_kwargs is None:
            raise ValueError(
                f"Actuator prim '{prim.GetPath()}' has a 'newton:powerSupply' relationship but no motor; "
                f"apply a motor schema such as {SchemaNames.DC_MOTOR}"
            )
        if len(power_supply_paths) > 1:
            warnings.warn(
                f"Actuator prim {prim.GetPath()} has {len(power_supply_paths)} power supplies; "
                "only the first is used, additional power supplies are ignored",
                NewtonWarning,
                stacklevel=2,
            )
        power_supply_path = power_supply_paths[0]
        power_supply_prim = stage.GetPrimAtPath(power_supply_path)
        if power_supply_prim.IsValid() and not power_supply_prim.IsActive():
            raise ValueError(
                f"Actuator prim '{prim.GetPath()}' targets '{power_supply_path}' in 'newton:powerSupply', "
                "which is inactive"
            )
        try:
            power_supply = _parse_power_supply_prim(power_supply_prim) if power_supply_prim.IsValid() else None
        except ValueError as exc:
            raise ValueError(f"Actuator prim '{prim.GetPath()}': {exc}") from None
        if power_supply is None:
            raise ValueError(
                f"Actuator prim '{prim.GetPath()}' targets '{power_supply_path}' in 'newton:powerSupply', "
                f"which is not a power supply prim (e.g. {SchemaNames.DC_SOURCE} or {SchemaNames.BATTERY})"
            )
        motor_kwargs["use_power_supply"] = True
    if motor_class is not None:
        try:
            motor_class.resolve_arguments(motor_kwargs)
        except ValueError as exc:
            raise ValueError(f"Actuator prim '{prim.GetPath()}': {exc}") from None

    if not control_schema_registered:
        claimed: set[str] = set()
        for cls, kwargs in component_specs:
            try:
                claimed.update(cls.resolve_arguments(kwargs))
            except ValueError as exc:
                raise ValueError(f"Actuator prim '{prim.GetPath()}': {exc}") from None
        try:
            control_params = set(control_class.resolve_arguments({}))
        except (ValueError, KeyError, TypeError):
            control_params = set()
        control_kwargs = {
            name: value for name, value in control_kwargs.items() if name not in claimed or name in control_params
        }

    try:
        resolved_control = control_class.resolve_arguments(control_kwargs)
        _validate_spaces(
            resolved_control.get("output_space", getattr(control_class, "output_space", OutputSpace.EFFORT)),
            (getattr(cls, "input_space", OutputSpace.EFFORT) for cls in clamping_classes),
            motor_class is not None,
        )
    except ValueError as exc:
        raise ValueError(f"Actuator prim '{prim.GetPath()}': {exc}") from None

    return ActuatorParsed(
        control_class=control_class,
        control_kwargs=control_kwargs,
        component_specs=component_specs,
        target_path=target_paths[0],
        power_supply_path=power_supply_path,
    )
