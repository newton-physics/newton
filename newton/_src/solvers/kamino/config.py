# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""
Defines configurations for :class:`SolverKamino`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, Literal

import numpy as np
import warp as wp

from ...core.types import override
from ...sim import Model, ModelBuilder
from ...utils.deprecation import warn_deprecation

###
# Module interface
###

__all__ = [
    "CollisionDetectorConfig",
    "ConfigBase",
    "ConstrainedDynamicsConfig",
    "ConstraintStabilizationConfig",
    "ForwardKinematicsSolverConfig",
    "LOXSolverConfig",
    "PADMMSolverConfig",
    "SCCAPGDConfig",
    "SCCSolverConfig",
]

_DYNAMICS_SOLVER_USD = "newton:kamino:dynamicsSolver"
_SCC_SCENE_API = "NewtonKaminoSccSceneAPI"
_SCC_BILATERAL_SOLVER_USD = "newton:kamino:scc:bilateral:numericalSolver"
_SCC_BILATERAL_TOKENS = {"lltb": "LLTB", "lltbrcm": "LLTBRCM"}
_SCC_SCENE_SETTINGS = {
    "warmstart_mode": (str, "warmstarting"),
    "bilateral_solver_type": (str, "bilateral:numericalSolver"),
    "unilateral_solver": (str, "unilateral:numericalSolver"),
    "omega": (wp.float32, "unilateral:pgs:omega"),
    "inequality_sweeps_per_iteration": (wp.int32, "unilateral:pgs:sweepsPerIteration"),
    "apgd_max_iterations": (wp.int32, "unilateral:apgd:maxIterations"),
    "apgd_max_nonlinear_corrections": (wp.int32, "unilateral:apgd:maxNonlinearCorrections"),
    "apgd_tolerance": (wp.float32, "unilateral:apgd:tolerance"),
    "tolerance": (wp.float32, "tolerance"),
}


def _read_scene_setting(value: Any, context: dict[str, Any]) -> Any:
    """Read authored scene defaults without treating time samples as settings."""
    from pxr import Usd

    attr = context["prim"].GetAttribute(context["attr"].usd_attribute_name)
    if attr.GetResolveInfo(Usd.TimeCode.Default()).GetSource() == Usd.ResolveInfoSourceDefault:
        return value
    return None


def _read_scene_fallback(_value: Any, context: dict[str, Any], *, usd_name: str) -> Any:
    """Capture a composed schema fallback separately from an authored setting."""
    from pxr import Usd

    from ...usd.utils import has_applied_api_schema  # noqa: PLC0415

    prim = context["prim"]
    attr = prim.GetAttribute(usd_name)
    time = Usd.TimeCode.Default()
    source = attr.GetResolveInfo(time).GetSource() if attr else Usd.ResolveInfoSourceNone
    if (
        usd_name == _DYNAMICS_SOLVER_USD
        and source != Usd.ResolveInfoSourceDefault
        and has_applied_api_schema(prim, _SCC_SCENE_API)
        and not Usd.SchemaRegistry().FindAppliedAPIPrimDefinition(_SCC_SCENE_API)
    ):
        raise ImportError(
            f"Importing the SCC solver selection on {prim.GetPath()} requires a version of "
            f"newton-usd-schemas that provides {_SCC_SCENE_API}."
        )
    if source == Usd.ResolveInfoSourceFallback:
        return attr.Get(time)
    return None


def _finalize_scene_setting(_builder: ModelBuilder, model: Model, attr: ModelBuilder.CustomAttribute) -> None:
    # Registered ONCE attributes normally allocate a default row, which would mask
    # a Python fallback and make an omitted field indistinguishable from false or zero.
    if 0 in attr.values:
        model.add_attribute(
            attr.name, attr.build_array(1, model.device), attr.frequency, attr.assignment, attr.namespace
        )


def _register_scene_setting(
    builder: ModelBuilder, name: str, dtype: type, usd_name: str, *, fallback: bool = False
) -> None:
    attribute = ModelBuilder.CustomAttribute(
        name=name,
        frequency=Model.AttributeFrequency.ONCE,
        assignment=Model.AttributeAssignment.MODEL,
        dtype=dtype,
        namespace="kamino",
        usd_attribute_name="*" if fallback else usd_name,
        usd_value_transformer=partial(_read_scene_fallback, usd_name=usd_name) if fallback else _read_scene_setting,
    )
    builder.add_custom_attribute(attribute)
    builder._add_custom_attribute_model_finalizer(attribute.key, _finalize_scene_setting)


def _model_scene_setting(model: Model, name: str) -> Any:
    setting = getattr(getattr(model, "kamino", None), name, None)
    if isinstance(setting, wp.array):
        return setting.numpy()[0].item()
    return setting[0] if setting is not None else None


def _register_dynamics_solver_settings(builder: ModelBuilder) -> None:
    _register_scene_setting(builder, "dynamics_solver", str, _DYNAMICS_SOLVER_USD)
    _register_scene_setting(builder, "dynamics_solver_fallback", str, _DYNAMICS_SOLVER_USD, fallback=True)


def _scene_dynamics_solver(model: Model, *, use_schema_fallback: bool) -> str | None:
    authored = _model_scene_setting(model, "dynamics_solver")
    if authored is not None and authored not in {"padmm", "scc"}:
        raise ValueError(f'{_DYNAMICS_SOLVER_USD} must be "padmm" or "scc", got {authored!r}.')
    if authored is not None:
        return authored
    if use_schema_fallback:
        return _model_scene_setting(model, "dynamics_solver_fallback")
    return None


def _apply_scc_scene_settings(model: Model, values: dict[str, Any]) -> None:
    settings = {
        name: value for name in _SCC_SCENE_SETTINGS if (value := _model_scene_setting(model, f"scc_{name}")) is not None
    }
    bilateral = settings.pop("bilateral_solver_type", None)
    if bilateral is None and "bilateral_solver_type" not in values:
        bilateral = _model_scene_setting(model, "scc_bilateral_solver_fallback")
    if bilateral is not None:
        if bilateral not in _SCC_BILATERAL_TOKENS:
            raise ValueError(f'{_SCC_BILATERAL_SOLVER_USD} must be "lltb" or "lltbrcm", got {bilateral!r}.')
        values["bilateral_solver_type"] = _SCC_BILATERAL_TOKENS[bilateral]

    for name in ("unilateral_solver", "warmstart_mode", "tolerance"):
        if name in settings:
            values[name] = settings[name]

    unilateral = values.get("unilateral_solver", "pgs")
    if unilateral == "pgs":
        for name in ("omega", "inequality_sweeps_per_iteration"):
            if name in settings:
                values[name] = settings[name]
    elif unilateral == "apgd":
        apgd_settings = {
            name.removeprefix("apgd_"): value for name, value in settings.items() if name.startswith("apgd_")
        }
        if apgd_settings:
            fallback = values.get("apgd", SCCAPGDConfig())
            values["apgd"] = replace(fallback, **apgd_settings)


###
# Types
###


def _warn_cull_speculative_contacts_deprecated() -> None:
    warn_deprecation(
        "ConstrainedDynamicsConfig.cull_speculative_contacts is deprecated in Newton 1.9 and has no effect; "
        "use cull_unreachable_contacts, or set the contact gap of the shapes to zero to ignore all "
        "speculative contacts."
    )


def _warn_compl_tolerance_deprecated() -> None:
    warn_deprecation(
        "PADMMSolverConfig.compl_tolerance is deprecated in Newton 1.9 and has no effect; "
        "PADMM converges on its primal and dual residuals only."
    )


@dataclass
class ConfigBase:
    """
    Defines a base class for configuration containers providing interfaces for
    registering custom attributes and parsing configurations from a Newton model.
    """

    @staticmethod
    def register_custom_attributes(builder: ModelBuilder) -> None:
        """
        Registers custom attributes for config type with the given builder.

        Args:
            builder: The model builder instance with which to register the custom attributes.
        """
        pass

    @staticmethod
    def from_model(model: Model, **kwargs: dict[str, Any]) -> ConfigBase:
        """
        Creates a :class:`ConfigBase` by attempting to parse custom attributes from a :class:`Model` if available.

        Args:
            model: The Newton model from which to parse configurations.
        """
        return ConfigBase(**kwargs)

    def validate(self) -> None:
        """
        Validates the config parameters to ensure they are within acceptable ranges and consistent with each other.

        Raises:
            ValueError: If any parameter is out of range or if there are inconsistencies between parameters.
            TypeError: If any parameter is of an incorrect type.
        """
        pass


@dataclass
class CollisionDetectorConfig(ConfigBase):
    """
    A container to hold configurations for the internal collision detector used for contact generation.
    """

    pipeline: Literal["primitive", "unified"] = "unified"
    """
    The type of collision-detection pipeline to use, either `primitive` or `unified`.\n
    Defaults to `unified`.
    """

    broadphase: Literal["nxn", "sap", "explicit"] = "explicit"
    """
    The broad-phase collision-detection to use (`nxn`, `sap`, or `explicit`).\n
    Defaults to `explicit`.
    """

    bvtype: Literal["aabb", "bs"] = "aabb"
    """
    The type of bounding volume to use in the broad-phase.\n
    Defaults to `aabb`.
    """

    max_contacts: int | None = None
    """
    Model-wide cap on contact buffer capacity during collision-detector
    initialization.\n
    When ``max_contacts_per_world`` is None, the geometry-based estimate is
    capped at this value; otherwise this field is ignored.\n
    Defaults to ``None``, leaving the geometry-based estimate uncapped.
    """

    max_contacts_per_world: int | None = None
    """
    Per-world contact buffer capacity override.\n
    When set, allocates ``max_contacts_per_world`` contacts for every world
    (``num_worlds * max_contacts_per_world`` total), bypassing the
    geometry-based estimate and ``max_contacts``.\n
    Defaults to ``None``.
    """

    max_contacts_per_pair: int | None = None
    """
    The maximum number of contacts to generate per candidate geom-pair.\n
    Used to compute the total maximum contacts allocated for the model,
    in conjunction with the total number of candidate geom-pairs.\n
    Defaults to `DEFAULT_GEOM_PAIR_MAX_CONTACTS` (`12`) if unspecified.
    """

    max_triangle_pairs: int | None = None
    """
    The maximum number of triangle-primitive shape pairs to consider in the narrow-phase.\n
    Used only when the model contains triangle meshes or heightfields.\n
    Defaults to `DEFAULT_TRIANGLE_MAX_PAIRS` (`1_000_000`) if unspecified.
    """

    default_gap: float | None = None
    """
    The default detection gap [m] applied as a floor to per-geometry gaps.\n
    Defaults to `DEFAULT_GEOM_PAIR_CONTACT_GAP` (`0.0`) if unspecified.
    """

    friction_mix_mode: Literal["average", "multiply", "max", "min", "geometric_average"] | None = None
    """
    The mixing mode to use for the friction of contacts generated by the detector.\n
    If unspecified, :class:`SolverKamino` uses ``materials.friction_mix_mode`` from
    its own config, and a standalone detector uses `average`.\n
    Defaults to ``None``.
    """

    restitution_mix_mode: Literal["average", "multiply", "max", "min", "geometric_average"] | None = None
    """
    The mixing mode to use for the restitution of contacts generated by the detector.\n
    If unspecified, :class:`SolverKamino` uses ``materials.restitution_mix_mode`` from
    its own config, and a standalone detector uses `average`.\n
    Defaults to ``None``.
    """

    @override
    @staticmethod
    def register_custom_attributes(builder: ModelBuilder) -> None:
        """
        Registers custom attributes for the CollisionDetector solver config with the given builder.

        Note: Currently, this class does not have any custom attributes registered,
        as only those supported by the Kamino USD scene API have been included. More
        will be added in the future as latter is being developed.

        Args:
            builder: The model builder instance with which to register the custom attributes.
        """
        pass  # TODO: Add custom attributes for the CD when supported by the Kamino USD scene API

    @override
    @staticmethod
    def from_model(model: Model, **kwargs: dict[str, Any]) -> CollisionDetectorConfig:
        """
        Creates a :class:`CollisionDetectorConfig` by attempting to
        parse custom attributes from a :class:`Model` if available.

        Args:
            model: The Newton model from which to parse configurations.
        """
        cfg = CollisionDetectorConfig(**kwargs)

        # TODO: Implement these

        # Return the fully constructed config with configurations
        # parsed from the model's custom attributes if available,
        # otherwise using defaults or provided kwargs.
        return cfg

    @override
    def validate(self) -> None:
        """
        Validates the current values held by the :class:`CollisionDetectorConfig` instance.
        """
        # Import here to avoid module-level imports and circular dependencies
        from ._src.core.materials import MaterialMixMode  # noqa: PLC0415
        from ._src.geometry import BoundingVolumeType, BroadPhaseType, CollisionPipelineType  # noqa: PLC0415
        from ._src.geometry.contacts import (  # noqa: PLC0415
            DEFAULT_GEOM_PAIR_CONTACT_GAP,
            DEFAULT_GEOM_PAIR_MAX_CONTACTS,
            DEFAULT_TRIANGLE_MAX_PAIRS,
        )

        # Check that the string literals provided correspond to supported enum types, and raise an error if not
        pipelines_supported = [e.name.lower() for e in CollisionPipelineType]
        if self.pipeline not in pipelines_supported:
            raise ValueError(f"Invalid CD pipeline type: {self.pipeline}. Valid options are: {pipelines_supported}")
        broadphases_supported = [e.name.lower() for e in BroadPhaseType]
        if self.broadphase not in broadphases_supported:
            raise ValueError(
                f"Invalid CD broad-phase type: {self.broadphase}. Valid options are: {broadphases_supported}"
            )
        bvtypes_supported = [e.name.lower() for e in BoundingVolumeType]
        if self.bvtype not in bvtypes_supported:
            raise ValueError(f"Invalid CD bounding-volume type: {self.bvtype}. Valid options are: {bvtypes_supported}")
        if self.friction_mix_mode is not None:
            MaterialMixMode.from_string(self.friction_mix_mode)
        if self.restitution_mix_mode is not None:
            MaterialMixMode.from_string(self.restitution_mix_mode)

        # Ensure that max_contacts, if specified, is non-negative
        if self.max_contacts is not None and self.max_contacts < 0:
            raise ValueError(f"Invalid max_contacts: {self.max_contacts}. Must be non-negative.")
        if self.max_contacts_per_world is not None and self.max_contacts_per_world < 0:
            raise ValueError(f"Invalid max_contacts_per_world: {self.max_contacts_per_world}. Must be non-negative.")
        if self.max_contacts_per_pair is not None and self.max_contacts_per_pair < 0:
            raise ValueError(f"Invalid max_contacts_per_pair: {self.max_contacts_per_pair}. Must be non-negative.")
        if self.max_triangle_pairs is not None and self.max_triangle_pairs < 0:
            raise ValueError(f"Invalid max_triangle_pairs: {self.max_triangle_pairs}. Must be non-negative.")

        # Check if optional arguments are specified and override with defaults if not
        if self.max_contacts_per_pair is None:
            self.max_contacts_per_pair = DEFAULT_GEOM_PAIR_MAX_CONTACTS
        if self.max_triangle_pairs is None:
            self.max_triangle_pairs = DEFAULT_TRIANGLE_MAX_PAIRS
        if self.default_gap is None:
            self.default_gap = DEFAULT_GEOM_PAIR_CONTACT_GAP

    @override
    def __post_init__(self):
        """Post-initialization to validate configurations."""
        self.validate()


_CONSTRAINT_RECOVERY_FIELDS = (
    "joint_recovery_time",
    "joint_recovery_speed",
    "limit_recovery_time",
    "limit_recovery_speed",
    "contact_recovery_time",
    "contact_recovery_speed",
    "contact_compliance",
    "limit_compliance",
)


@dataclass
class ConstraintStabilizationConfig(ConfigBase):
    """
    A container to hold configurations for global constraint stabilization parameters.

    PADMM and SCC share these settings. The recovery times are the spring-damper
    time scales ``c / k`` [s], giving the Euler positional bias ``phi / (dt + time)``.
    Compliant rows under Moreau use the midpoint violation and ``dt / 2 + time``.
    Their speed caps apply only to positional recovery. Bilateral joints remain
    hard; contacts and limits can opt into model stiffness/damping.

    The dimensionless ``alpha``, ``beta``, and ``gamma`` fields retain their
    legacy meaning. They apply to hard rows without an explicit recovery time.
    A recovery time takes precedence over the corresponding legacy fraction.
    Leaving all new settings at their defaults preserves the existing law.
    The new settings currently support PADMM and SCC, not LOX.
    """

    alpha: float = 0.01
    """
    Global default Baumgarte stabilization parameter for bilateral joint constraints.\n
    Must be in range `[0, 1.0]`.\n
    Defaults to `0.01`.
    """

    beta: float = 0.01
    """
    Global default Baumgarte stabilization parameter for unilateral joint-limit constraints.\n
    Must be in range `[0, 1.0]`.\n
    Defaults to `0.01`.
    """

    gamma: float = 0.01
    """
    Global default Baumgarte stabilization parameter for unilateral contact constraints.\n
    Must be in range `[0, 1.0]`.\n
    Defaults to `0.01`.
    """

    delta: float = 1.0e-6
    """
    Contact penetration margin used for unilateral contact constraints.\n
    Contacts within this distance [m] of touching get no stabilization bias, and external
    contacts separated by no more than it are never culled as speculative.\n
    Must be non-negative.\n
    Defaults to `1.0e-6`.
    """

    joint_recovery_time: float | None = field(default=None, kw_only=True)
    """Global bilateral recovery time [s]; ``None`` retains legacy ``alpha / dt``."""

    joint_recovery_speed: float = field(default=math.inf, kw_only=True)
    """Maximum bilateral recovery speed [m/s or rad/s], applied independently to each row.

    The same numerical cap applies to linear and angular rows. Zero disables
    positional recovery; infinity leaves recovery uncapped.
    """

    limit_recovery_time: float | None = field(default=None, kw_only=True)
    """Global limit recovery time [s], overriding model ``c / k`` when set.

    ``None`` uses model damping for compliant limits and legacy ``beta / dt``
    for hard limits. An override sets effective damping to ``k * time`` in
    both the bias and the impulse-space compliance.
    """

    limit_recovery_speed: float = field(default=math.inf, kw_only=True)
    """Maximum limit recovery speed [m/s or rad/s], applied independently to each row.

    The same numerical cap applies to linear and angular limits. Zero disables
    positional recovery; infinity leaves recovery uncapped.
    """

    contact_recovery_time: float | None = field(default=None, kw_only=True)
    """Global contact recovery time [s], overriding model ``c / k`` when set.

    ``None`` uses model damping for compliant contacts and legacy ``gamma / dt``
    for hard contacts. Speculative positive gaps retain their ``gap / dt``
    closing allowance independently of this setting and the recovery-speed cap.
    """

    contact_recovery_speed: float = field(default=math.inf, kw_only=True)
    """Maximum normal penetration recovery speed [m/s]; infinity leaves recovery uncapped."""

    contact_compliance: bool = field(default=False, kw_only=True)
    """Use positive normal contact stiffness and damping as an implicit spring-damper.

    Positive per-contact stiffness takes precedence over the arithmetic mean of
    the two shape materials. Compliance is added only to the normal row as
    ``1 / (dt * (k * position_dt + c))``, where ``position_dt`` is ``dt`` for
    Euler and ``dt / 2`` for Moreau's remaining pose update. Moreau evaluates the
    violation at the midpoint and requires the internal collision detector.
    Non-positive or infinite stiffness retains hard contact.
    Compliant contacts obtain their bounce from the spring-damper and ignore
    material restitution. Tangential rows retain the existing Coulomb law.
    This option supports PADMM and SCC. LOX's separate option uses per-contact
    stiffness only and does not fall back to shape materials.
    """

    limit_compliance: bool = field(default=False, kw_only=True)
    """Use positive ``Model.joint_limit_ke`` and ``joint_limit_kd`` for implicit limits.

    Non-positive or infinite stiffness retains hard limits. This setting does not change
    limit detection, drive gains, or passive joint damping.
    Compliance uses the remaining pose-update interval: ``dt`` for Euler and
    ``dt / 2`` for Moreau, whose limit violations are evaluated at the midpoint.
    """

    @override
    @staticmethod
    def register_custom_attributes(builder: ModelBuilder) -> None:
        """
        Registers custom attributes for this config with the given builder.

        Note: Currently, not all configurations are registered as custom attributes,
        as only those supported by the Kamino USD scene API have been included. More
        will be added in the future as latter is being developed.

        Args:
            builder: The model builder instance with which to register the custom attributes.
        """
        # Create a default instance of the config to access default values for the attributes
        default_cfg = ConstraintStabilizationConfig()

        # Register KaminoSceneAPI attributes so the USD importer will store them on the model
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="constraints_alpha",
                frequency=Model.AttributeFrequency.ONCE,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=default_cfg.alpha,
                namespace="kamino",
                usd_attribute_name="newton:kamino:constraints:alpha",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="constraints_beta",
                frequency=Model.AttributeFrequency.ONCE,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=default_cfg.beta,
                namespace="kamino",
                usd_attribute_name="newton:kamino:constraints:beta",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="constraints_gamma",
                frequency=Model.AttributeFrequency.ONCE,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=default_cfg.gamma,
                namespace="kamino",
                usd_attribute_name="newton:kamino:constraints:gamma",
            )
        )
        for name in _CONSTRAINT_RECOVERY_FIELDS:
            stem, *suffix = name.split("_")
            usd_name = "newton:kamino:constraints:" + stem + "".join(word.title() for word in suffix)
            dtype = wp.bool if name.endswith("_compliance") else wp.float32
            _register_scene_setting(builder, f"constraints_{name}", dtype, usd_name)

    @override
    @staticmethod
    def from_model(model: Model, **kwargs: dict[str, Any]) -> ConstraintStabilizationConfig:
        """
        Creates a :class:`ConstraintStabilizationConfig` by attempting
        to parse custom attributes from a :class:`Model` if available.

        Args:
            model: The Newton model from which to parse configurations.
        """
        values = dict(kwargs)
        kamino_attrs = getattr(model, "kamino", None)
        if kamino_attrs is not None:
            for name in ("alpha", "beta", "gamma"):
                attribute = getattr(kamino_attrs, f"constraints_{name}", None)
                if attribute is not None:
                    values[name] = float(attribute.numpy()[0])
        for name in _CONSTRAINT_RECOVERY_FIELDS:
            value = _model_scene_setting(model, f"constraints_{name}")
            if value is not None:
                values[name] = None if name.endswith("_time") and value == -math.inf else value
        return ConstraintStabilizationConfig(**values)

    @override
    def validate(self) -> None:
        """
        Validates the current values held by the :class:`ConstraintStabilizationConfig` instance.
        """
        if not math.isfinite(self.alpha) or self.alpha < 0.0 or self.alpha > 1.0:
            raise ValueError(f"Invalid alpha: {self.alpha}. Must be in range [0, 1.0].")
        if not math.isfinite(self.beta) or self.beta < 0.0 or self.beta > 1.0:
            raise ValueError(f"Invalid beta: {self.beta}. Must be in range [0, 1.0].")
        if not math.isfinite(self.gamma) or self.gamma < 0.0 or self.gamma > 1.0:
            raise ValueError(f"Invalid gamma: {self.gamma}. Must be in range [0, 1.0].")
        if not math.isfinite(self.delta) or self.delta < 0.0:
            raise ValueError(f"Invalid delta: {self.delta}. Must be non-negative.")
        for name in _CONSTRAINT_RECOVERY_FIELDS:
            value = getattr(self, name)
            if name.endswith("_compliance"):
                if not isinstance(value, bool):
                    raise TypeError(f"{name} must be a boolean.")
            elif name.endswith("_time"):
                if value is not None and (not math.isfinite(value) or value < 0.0):
                    raise ValueError(f"{name} must be None or finite and non-negative [s].")
            elif math.isnan(value) or value < 0.0:
                raise ValueError(f"{name} must be non-negative; infinity means unlimited recovery.")

    def _has_recovery_settings(self) -> bool:
        """Identify opt-in shared recovery settings for backend validation."""
        for name in _CONSTRAINT_RECOVERY_FIELDS:
            value = getattr(self, name)
            if name.endswith("_time"):
                if value is not None:
                    return True
            elif name.endswith("_compliance"):
                if value:
                    return True
            elif value != math.inf:
                return True
        return False

    @override
    def __post_init__(self):
        """Post-initialization to validate configurations."""
        self.validate()


@dataclass
class ConstrainedDynamicsConfig(ConfigBase):
    """
    A container to hold configurations for the construction of the constrained forward dynamics problem.
    """

    preconditioning: bool = True
    """
    Set to `True` to enable preconditioning of the dual problem.\n
    Defaults to `True`.
    """

    linear_solver_type: Literal["LLTB", "LLTBRCM", "LDL", "CR", "CRF"] = "LLTB"
    """
    The type of linear solver to use for the dynamics problem.\n
    See :class:`LinearSolverType` for available options.\n
    Defaults to 'LLTB' (:class:`LLTBlockedSolver`, dense blocked LLT). The
    RCM-reordered semi-sparse variant is available as 'LLTBRCM'
    (:class:`LLTBlockedRCMSolver`) and is currently opt-in pending further
    performance optimization.
    ``LDL`` selects block-sparse LDL transpose with an explicit diagonal D.
    Its default ordering is MECA; set ``linear_solver_kwargs={"ordering": "rcm"}``
    for Reverse Cuthill-McKee. Dense PADMM uses a full block pattern to
    accommodate changing contacts; sparse PADMM does not support it.
    """

    linear_solver_kwargs: dict[str, Any] = field(default_factory=dict)
    """
    Additional keyword arguments to pass to the linear solver.\n
    Defaults to an empty dictionary.
    """

    cull_unreachable_contacts: bool = True
    """
    Whether to cull the speculative contacts, i.e. the external contacts separated by more than
    :attr:`ConstraintStabilizationConfig.delta`, that cannot close their gap within the step.

    A contact is kept if its gap beyond :attr:`ConstraintStabilizationConfig.delta` is at most
    ``dt * (2 * v_a + 1 m/s)``, where ``v_a`` is the normal approach velocity of its points at the start
    of the step. The others would carry no impulse, but their large gap-closing velocity can prevent
    PADMM from converging. To ignore all speculative contacts instead, set the contact gap of the shapes
    to zero.

    The LOX backend keeps all speculative contacts independently of this setting.
    Defaults to `True`.
    """

    @property
    def cull_speculative_contacts(self) -> bool:
        """
        Deprecated, has no effect; see :attr:`cull_unreachable_contacts`.
        """
        _warn_cull_speculative_contacts_deprecated()
        return False

    @cull_speculative_contacts.setter
    def cull_speculative_contacts(self, value: bool) -> None:
        _warn_cull_speculative_contacts_deprecated()

    @override
    @staticmethod
    def register_custom_attributes(builder: ModelBuilder) -> None:
        """
        Registers custom attributes for the constrained dynamics problem configurations with the given builder.

        Note: Currently, not all configurations are registered as custom attributes,
        as only those supported by the Kamino USD scene API have been included. More
        will be added in the future as latter is being developed.

        Args:
            builder: The model builder instance with which to register the custom attributes.
        """
        # Register KaminoSceneAPI attributes so the USD importer will store them on the model
        # TODO: Rename `name` to this to "dynamics_preconditioning" or similar
        # TODO: Rename `usd_attribute_name` to "newton:kamino:usePreconditioning" or similar
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="constraints_use_preconditioning",
                frequency=Model.AttributeFrequency.ONCE,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.bool,
                default=True,
                namespace="kamino",
                usd_attribute_name="newton:kamino:constraints:usePreconditioning",
            )
        )

    @override
    @staticmethod
    def from_model(model: Model, **kwargs: dict[str, Any]) -> ConstrainedDynamicsConfig:
        """
        Creates a :class:`ConstrainedDynamicsConfig` by attempting to
        parse custom attributes from a :class:`Model` if available.

        Args:
            model: The Newton model from which to parse configurations.
        """
        cfg = ConstrainedDynamicsConfig(**kwargs)

        # Parse solver-specific attributes imported from USD
        kamino_attrs = getattr(model, "kamino", None)
        if kamino_attrs is not None:
            if hasattr(kamino_attrs, "constraints_use_preconditioning"):
                cfg.preconditioning = bool(kamino_attrs.constraints_use_preconditioning.numpy()[0])

        # Return the fully constructed config with configurations
        # parsed from the model's custom attributes if available,
        # otherwise using defaults or provided kwargs.
        return cfg

    @override
    def validate(self) -> None:
        """
        Validates the current values held by the :class:`ConstrainedDynamicsConfig` instance.
        """
        # Import here to avoid module-level imports and circular dependencies
        from ._src.linalg import LinearSolverNameToType  # noqa: PLC0415

        # Ensure that the linear solver type is a valid option
        supported_linear_solver_types = LinearSolverNameToType.keys()
        if self.linear_solver_type not in supported_linear_solver_types:
            raise ValueError(
                f"Invalid linear_solver_type: {self.linear_solver_type}. "
                f"Must be one of {supported_linear_solver_types}."
            )

    @override
    def __post_init__(self):
        """Post-initialization to validate configurations."""
        self.validate()


@dataclass
class PADMMSolverConfig:
    """
    A container to hold configurations for the PADMM forward dynamics solver.
    """

    primal_tolerance: float = 1e-6
    """
    The target tolerance on the total primal residual `r_primal`.\n
    Must be greater than zero. Defaults to `1e-6`.
    """

    dual_tolerance: float = 1e-6
    """
    The target tolerance on the total dual residual `r_dual`.\n
    Must be greater than zero. Defaults to `1e-6`.
    """

    dual_residual_mode: Literal["standard", "delassus"] = field(default="delassus", kw_only=True)
    """
    The definition of the dual residual `r_dual` between consecutive iterates.

    - `"standard"`: The ADMM residual `eta * (x - x_p) + rho * (y - y_p)`, with the penalty `rho` of each row.
    - `"delassus"`: The change `D @ (x - x_p)` of the constraint-space velocity, which ignores the drift of
      the impulses along the null space of the Delassus matrix, e.g. due to redundant constraints. It is zero
      on the joint rows dropped by `detect_redundant_kinematics`, whose velocity follows from the kept rows.

    Both are scaled by the inverse preconditioner. The setting of the first world applies to all worlds.
    The `"standard"` residual is always used with iterative linear solvers. Defaults to `"delassus"`.
    """

    restart_tolerance: float = 0.999
    """
    The tolerance on the total combined primal-dual residual `r_comb`,
    for determining when gradient acceleration should be restarted.\n
    Must be greater than zero. Defaults to `0.999`.
    """

    eta: float = 1e-5
    """
    The proximal regularization parameter.\n
    Must be greater than zero. Defaults to `1e-5`.
    """

    rho_0: float = 1.0
    """
    The initial value of the ALM penalty parameter.\n
    Must be greater than zero. Defaults to `1.0`.
    """

    rho_min: float = 1e-5
    """
    The lower-bound applied to the ALM penalty parameter.\n
    Used to ensure numerical stability when adaptive penalty updates are used.\n
    Must be greater than zero. Defaults to `1e-5`.
    """

    a_0: float = 1.0
    """
    The initial value of the acceleration parameter.\n
    Must be greater than zero. Defaults to `1.0`.
    """

    alpha: float = 10.0
    """
    The primal-dual residual threshold used to determine when penalty updates are needed.
    Must be greater than one. Defaults to `10.0`.
    """

    tau: float = 1.5
    """
    The factor by which the ALM penalty is increased/decreased when
    the primal-dual residual ratios exceed the threshold `alpha`.\n
    Must be greater than `1.0`. Defaults to `1.5`.
    """

    max_iterations: int = 200
    """
    The maximum number of solver iterations.\n
    Must be greater than zero. Defaults to `200`.
    """

    penalty_update_freq: int = 1
    """
    The permitted frequency of penalty updates.\n
    If zero, no updates are performed. Otherwise, updates are performed every
    `penalty_update_freq` iterations. Defaults to `1`.
    """

    penalty_update_method: Literal["fixed", "balanced"] = "fixed"
    """
    The penalty update method used to adapt the penalty parameter.\n
    Defaults to `fixed`. See :class:`PADMMPenaltyUpdate` for details.
    """

    linear_solver_tolerance: float = 0.0
    """
    The default absolute tolerance for the iterative linear solver.\n
    When zero, the iterative solver's own tolerance is left unchanged.\n
    When positive, the iterative solver's atol is initialized
    to this value at the start of each ADMM solve.\n
    Must be non-negative. Defaults to `0.0`.
    """

    linear_solver_tolerance_ratio: float = 0.0
    """
    The ratio used to adapt the iterative linear solver tolerance from the ADMM primal residual.\n
    When zero, the linear solver tolerance is not adapted (fixed tolerance).\n
    When positive, the linear solver absolute tolerance is
    set to `ratio * ||r_primal||_2` at each ADMM iteration.\n
    Must be non-negative. Defaults to `0.0`.
    """

    use_acceleration: bool = True
    """
    Enables Nesterov-type acceleration, i.e. use APADMM instead of standard PADMM.\n
    Defaults to `True`.
    """

    use_graph_conditionals: bool = True
    """
    Enables use of CUDA graph conditional nodes in iterative solvers.\n
    If `False`, replaces `wp.capture_while` with unrolled for-loops over max iterations.\n
    Defaults to `True`.
    """

    warmstart_mode: Literal["none", "internal", "containers"] = "containers"
    """
    Warmstart mode to be used for the dynamics solver.\n
    See :class:`PADMMWarmStartMode` for the available options.\n
    Defaults to `containers` to warmstart from the solver data containers.
    """

    warmstart_scale: float = 0.9
    """
    Scale applied to cached constraint forces during warm-starting.\n
    Must be in the range [0, 1]. Defaults to `0.9`.

    PADMM converges to a minimum-norm deviation from its initial guess. Scaling
    the warm-start forces makes null-space forces converge to the overall
    minimum-norm solution. This does not apply to the redundant kinematic joint
    rows dropped by `detect_redundant_kinematics`, whose internal stress is
    carried by the kept rows.
    """

    contact_warmstart_method: Literal[
        "key_and_position",
        "geom_pair_net_force",
        "geom_pair_net_wrench",
        "key_and_position_with_net_force_backup",
        "key_and_position_with_net_wrench_backup",
    ] = "key_and_position"
    """
    Method to be used for warm-starting contacts.\n
    See :class:`WarmstarterContacts.Method` for available options.\n
    Defaults to `key_and_position`.
    """

    contact_primal_relative_tolerance: float = field(default=3e-7, kw_only=True)
    """
    Relative primal tolerance of the contact constraints. The primal residual of each contact is tested
    against ``primal_tolerance + contact_primal_relative_tolerance * |z|``, where ``|z|`` is the largest
    component of its dual variable, i.e. of its augmented velocity in preconditioned units. To keep the
    reported primal residual comparable to ``primal_tolerance``, the residual of each contact is scaled by
    ``primal_tolerance / (primal_tolerance + contact_primal_relative_tolerance * |z|)``. The balanced
    penalty update also uses this scaled residual.

    The float32 rounding of the dual variable bounds the primal residual from below by a few ulps of ``|z|``,
    e.g. on speculative contacts at small time steps. The default of about ``2.5`` float32 epsilons should not
    need to be changed. Ignored with a zero `primal_tolerance`. The setting of the first world applies to all
    worlds. Must be non-negative. Defaults to `3e-7`.
    """

    detect_redundant_kinematics: bool = field(default=True, kw_only=True)
    """
    Whether to drop the numerically redundant kinematic joint constraints, e.g. of closed kinematic loops,
    which make the Delassus matrix singular and can prevent convergence.

    The kept rows still enforce all joint constraints, so the motion is unchanged, and the `"delassus"` dual
    residual excludes the dropped rows. The dropped rows carry no impulse, up to the disagreement of their
    velocity targets with those of the kept rows, e.g. from the position errors of nearly redundant rows. The
    detection only runs for models with closed kinematic loops, and is turned off with iterative linear
    solvers. See :class:`RedundantRowShift` for details.

    Must be the same in all worlds. Defaults to `True`.
    """

    redundant_kinematics_pivot_threshold: float = field(default=1e-5, kw_only=True)
    """
    The relative pivot below which `detect_redundant_kinematics` drops a kinematic joint constraint.

    The relative pivot does not depend on the units or the scaling of the rows whose Delassus diagonal exceeds
    float32 epsilon, about 1.2e-7, and the default should not need to be changed. Must be the same in all
    worlds, and in the range (0, 1). Defaults to `1e-5`.
    """

    redundant_kinematics_update: Literal["once", "checked", "always"] = field(default="checked", kw_only=True)
    """
    When `detect_redundant_kinematics` updates the dropped kinematic joint constraints.

    - `"once"`: Detect them at the default state of the model when creating the solver, and keep them, also
      across resets, or until the joints or the default pose change in the model. The default state must not
      be singular, and the dropped rows are wrong at singular configurations, e.g. a straightened loop, where
      the solver may not converge.
    - `"checked"`: Check the dropped rows at every step, and repeat the detection in the worlds that fail,
      which avoids most of its cost. See :class:`RedundantRowShift` for details.
    - `"always"`: Repeat the detection at every step, mostly useful for debugging.

    Must be the same in all worlds. Defaults to `"checked"`.
    """

    unpenalized_bilateral_rows: bool = field(default=True, kw_only=True)
    """
    Whether to remove the ALM penalty from the bilateral joint constraints, i.e. the joint dynamics and
    kinematic rows, which are then solved exactly at each iteration up to the proximal regularization `eta`.

    This speeds up convergence, but requires a Delassus matrix that is well-conditioned on the joint
    constraints, i.e. a system without redundant kinematic constraints, or `detect_redundant_kinematics`.
    Turned off with iterative linear solvers. Defaults to `True`.
    """

    @property
    def compl_tolerance(self) -> float:
        """
        Deprecated, has no effect.

        The convergence test no longer checks the complementarity of the slack and dual variables, which the
        projection makes exactly complementary, so that it only vanishes with the primal residual.
        """
        _warn_compl_tolerance_deprecated()
        return float("inf")

    @compl_tolerance.setter
    def compl_tolerance(self, value: float) -> None:
        _warn_compl_tolerance_deprecated()

    @override
    @staticmethod
    def register_custom_attributes(builder: ModelBuilder) -> None:
        """
        Registers custom attributes for the PADMM solver configurations with the given builder.

        Note: Currently, not all configurations are registered as custom attributes,
        as only those supported by the Kamino USD scene API have been included. More
        will be added in the future as latter is being developed.

        Args:
            builder: The model builder instance with which to register the custom attributes.
        """
        # Import here to avoid module-level imports and circular dependencies
        from ._src.solvers.padmm import PADMMWarmStartMode  # noqa: PLC0415

        # Separately register `newton:maxSolverIterations` from
        # `KaminoSceneAPI` so we have access to it through the model.
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="max_solver_iterations",
                frequency=Model.AttributeFrequency.ONCE,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=-1,
                namespace="kamino",
                usd_attribute_name="newton:maxSolverIterations",
            )
        )

        # Register KaminoSceneAPI attributes so the USD importer will store them on the model
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="padmm_primal_tolerance",
                frequency=Model.AttributeFrequency.ONCE,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=1e-6,
                namespace="kamino",
                usd_attribute_name="newton:kamino:padmm:primalTolerance",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="padmm_dual_tolerance",
                frequency=Model.AttributeFrequency.ONCE,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=1e-6,
                namespace="kamino",
                usd_attribute_name="newton:kamino:padmm:dualTolerance",
            )
        )
        # Has no effect, since PADMM converges on its primal and dual residuals only
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="padmm_complementarity_tolerance",
                frequency=Model.AttributeFrequency.ONCE,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=1e-6,
                namespace="kamino",
                usd_attribute_name="newton:kamino:padmm:complementarityTolerance",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="padmm_use_acceleration",
                frequency=Model.AttributeFrequency.ONCE,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.bool,
                default=True,
                namespace="kamino",
                usd_attribute_name="newton:kamino:padmm:useAcceleration",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="padmm_warmstarting",
                frequency=Model.AttributeFrequency.ONCE,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=str,
                default="containers",
                namespace="kamino",
                usd_attribute_name="newton:kamino:padmm:warmstarting",
                usd_value_transformer=PADMMWarmStartMode.parse_usd_attribute,
            )
        )

    @override
    @staticmethod
    def from_model(model: Model, **kwargs: dict[str, Any]) -> PADMMSolverConfig:
        """
        Creates a :class:`PADMMSolverConfig` by attempting to
        parse custom attributes from a :class:`Model` if available.

        Args:
            model: The Newton model from which to parse configurations.
        """
        cfg = PADMMSolverConfig(**kwargs)

        # Parse solver-specific attributes imported from USD
        kamino_attrs = getattr(model, "kamino", None)
        if kamino_attrs is not None:
            if hasattr(kamino_attrs, "max_solver_iterations"):
                max_iterations = kamino_attrs.max_solver_iterations.numpy()[0]
                if max_iterations >= 0:
                    cfg.max_iterations = max_iterations
            if hasattr(kamino_attrs, "padmm_primal_tolerance"):
                cfg.primal_tolerance = float(kamino_attrs.padmm_primal_tolerance.numpy()[0])
            if hasattr(kamino_attrs, "padmm_dual_tolerance"):
                cfg.dual_tolerance = float(kamino_attrs.padmm_dual_tolerance.numpy()[0])
            if hasattr(kamino_attrs, "padmm_warmstarting"):
                cfg.warmstart_mode = kamino_attrs.padmm_warmstarting[0]
            if hasattr(kamino_attrs, "padmm_use_acceleration"):
                cfg.use_acceleration = bool(kamino_attrs.padmm_use_acceleration.numpy()[0])

        # Return the fully constructed config with configurations
        # parsed from the model's custom attributes if available,
        # otherwise using defaults or provided kwargs.
        return cfg

    @override
    def validate(self) -> None:
        """
        Validates the current values held by the :class:`PADMMSolverConfig` instance.
        """
        # Import here to avoid module-level imports and circular dependencies
        from ._src.solvers.padmm import PADMMPenaltyUpdate, PADMMWarmStartMode  # noqa: PLC0415
        from ._src.solvers.warmstart import WarmstarterContacts  # noqa: PLC0415

        # Ensure that the scalar parameters are within valid ranges
        if self.primal_tolerance < 0.0:
            raise ValueError(f"Invalid primal tolerance: {self.primal_tolerance}. Must be non-negative.")
        if self.dual_tolerance < 0.0:
            raise ValueError(f"Invalid dual tolerance: {self.dual_tolerance}. Must be non-negative.")
        if self.contact_primal_relative_tolerance < 0.0:
            raise ValueError(
                f"Invalid contact primal relative tolerance: {self.contact_primal_relative_tolerance}. "
                "Must be non-negative."
            )
        if not (0.0 <= self.restart_tolerance < 1.0):
            raise ValueError(f"Invalid restart tolerance: {self.restart_tolerance}. Must be in the range [0.0, 1.0).")
        if self.eta <= 0.0:
            raise ValueError(f"Invalid proximal parameter: {self.eta}. Must be greater than zero.")
        if self.rho_0 <= 0.0:
            raise ValueError(f"Invalid initial ALM penalty: {self.rho_0}. Must be greater than zero.")
        if self.rho_min <= 0.0:
            raise ValueError(f"Invalid minimum ALM penalty: {self.rho_min}. Must be greater than zero.")
        if self.a_0 <= 0.0:
            raise ValueError(f"Invalid initial acceleration parameter: {self.a_0}. Must be greater than zero.")
        if self.alpha <= 1.0:
            raise ValueError(f"Invalid penalty threshold: {self.alpha}. Must be greater than one.")
        if self.tau <= 1.0:
            raise ValueError(f"Invalid penalty increment factor: {self.tau}. Must be greater than one.")
        if self.max_iterations <= 0:
            raise ValueError(f"Invalid maximum iterations: {self.max_iterations}. Must be a positive integer.")
        if self.penalty_update_freq < 0:
            raise ValueError(f"Invalid penalty update frequency: {self.penalty_update_freq}. Must be non-negative.")
        if self.linear_solver_tolerance < 0.0:
            raise ValueError(f"Invalid linear solver tolerance: {self.linear_solver_tolerance}. Must be non-negative.")
        if self.linear_solver_tolerance_ratio < 0.0:
            raise ValueError(
                f"Invalid linear solver tolerance ratio: {self.linear_solver_tolerance_ratio}. Must be non-negative."
            )
        if not 0.0 <= self.warmstart_scale <= 1.0:
            raise ValueError(f"Invalid warmstart scale: {self.warmstart_scale}. Must be in the range [0, 1].")
        if not 0.0 < self.redundant_kinematics_pivot_threshold < 1.0:
            raise ValueError(
                f"Invalid redundant kinematics pivot threshold: {self.redundant_kinematics_pivot_threshold}. "
                "Must be in the range (0, 1)."
            )
        if self.redundant_kinematics_update not in ("once", "checked", "always"):
            raise ValueError(
                f"Invalid redundant kinematics update: {self.redundant_kinematics_update}. "
                "Must be one of ['once', 'checked', 'always']."
            )
        if self.dual_residual_mode not in ("standard", "delassus"):
            raise ValueError(
                f"Invalid dual residual mode: {self.dual_residual_mode}. Must be either 'standard' or 'delassus'."
            )

        # Ensure that the enum-valued parameters are valid options
        # Conversion to enum-type configs will raise an error
        # if the corresponding input string is invalid.
        PADMMPenaltyUpdate.from_string(self.penalty_update_method)
        PADMMWarmStartMode.from_string(self.warmstart_mode)
        WarmstarterContacts.Method.from_string(self.contact_warmstart_method)

    @override
    def __post_init__(self):
        """Post-initialization to validate configurations."""
        self.validate()


@dataclass(kw_only=True)
class SCCAPGDConfig:
    """Controls for the APGD unilateral subsolver.

    Select APGD and set these controls before constructing the solver::

        config = newton.solvers.SolverKamino.Config(dynamics_solver="scc")
        config.scc.unilateral_solver = "apgd"
        config.scc.apgd.max_iterations = 64
        config.scc.apgd.max_nonlinear_corrections = 1
        config.scc.apgd.tolerance = 1.0e-5
        solver = newton.solvers.SolverKamino(model, config=config)

    Iteration budgets are upper limits. The inner and nonlinear loops stop
    early in each world when their residual meets :attr:`tolerance`.
    The nonlinear correction loop is separate
    from the bilateral/unilateral alternation controlled by
    :attr:`SCCSolverConfig.max_alternating_iterations` and
    :attr:`SCCSolverConfig.bilateral_solve_interval`. Schur mode eliminates
    bilateral rows during the unilateral solve and recovers their impulses
    afterward.

    The SCC scene schema exposes the iteration and correction budgets and
    the residual tolerance.
    CUDA execution requires a Warp build and CUDA driver supporting CUDA
    12.4+ conditional graphs. Capture the solve for GPU-only loop control;
    uncaptured CUDA execution reads conditions back to the host.
    """

    max_iterations: int = 64
    """Maximum accepted APGD steps per frozen-correction quadratic solve.

    After an accepted step, the inner loop stops if its frozen-correction
    residual meets :attr:`tolerance`. If the budget is exhausted, the nonlinear
    loop relaxes the partial solution, checks its fresh residual, and starts
    another correction if needed and budget remains.
    """

    max_backtracks: int = 24
    """Maximum trial steps per APGD iteration, including the initial trial.

    The search stops on a finite step satisfying the quadratic curvature test,
    which has a roundoff allowance independent of :attr:`tolerance`. Exhaustion
    or non-finite data sets ``apgd_line_search_failed`` in the terminal status,
    retains the last accepted impulses, and stops all APGD loops for that world.
    """

    max_nonlinear_corrections: int = 1
    """Maximum De Saxce fixed-point iterations per unilateral phase.

    Each iteration freezes the correction for one inner APGD solve. The
    default of one performs a single frozen-correction approximation.
    Increase this budget for tighter nonlinear contact accuracy; increasing
    ``max_iterations`` alone cannot resolve a stale correction. The nonlinear
    loop stops when the fresh residual meets :attr:`tolerance`. Exhaustion
    returns the last accepted, possibly unconverged impulses without raising
    an exception; the residual remains available in the terminal status.
    """

    tolerance: float = 1.0e-5
    """Shared absolute infinity-norm tolerance on inner and nonlinear natural maps.

    The inner map uses the frozen correction; the nonlinear map recomputes
    it at the accepted impulse after relaxation. Both use a unit projection
    step, independent of the APGD step size and contact count. The residual
    type is fixed. Backtracking uses a curvature test instead. Full-system
    status checks use the independent :attr:`SCCSolverConfig.tolerance`.
    """

    relaxation: float = 1.0
    """Damping of each De Saxce impulse update, in ``(0, 1]``.

    After each inner solve, blend its output with the impulse at the start of
    the correction before testing the nonlinear residual. This convex
    combination preserves feasibility. A failed line search skips relaxation.
    """

    def validate(self) -> None:
        """Reject non-finite tolerances and invalid nonlinear or inner budgets."""
        for name in ("max_iterations", "max_backtracks", "max_nonlinear_corrections"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"`{name}` must be a positive integer.")
        if isinstance(self.tolerance, bool) or not math.isfinite(self.tolerance) or self.tolerance < 0.0:
            raise ValueError("`tolerance` must be finite and non-negative.")
        if isinstance(self.relaxation, bool) or not math.isfinite(self.relaxation) or not 0.0 < self.relaxation <= 1.0:
            raise ValueError("`relaxation` must be finite and in (0, 1].")

    def __post_init__(self) -> None:
        """Validate constructor arguments."""
        self.validate()


@dataclass
class SCCSolverConfig:
    """
    Configure the Split Constraint Coupling (SCC) forward dynamics solver.
    """

    unilateral_solver: Literal["pgs", "apgd"] = field(default="pgs", kw_only=True)
    """Backend for bounded rows, limits, and contacts. Defaults to ``pgs``.

    The ``apgd`` backend uses frozen De Saxce corrections around accelerated
    cone-QP solves. It retains the existing bilateral coupling controls.
    Nonlinear convergence depends on the contact problem and iteration budget.
    """

    apgd: SCCAPGDConfig = field(default_factory=SCCAPGDConfig, kw_only=True)
    """APGD iteration controls; unused by the default PGS backend."""

    tolerance: float = 1e-5
    """
    The convergence tolerance on the projected update size.
    Must be non-negative. Defaults to `1e-5`.
    """

    regularization: float = 1e-6
    """
    Diagonal regularization added to each PGS projected update denominator.
    Unused by APGD, which uses backtracking on the existing dual operator.
    Must be positive. Defaults to `1e-6`.
    """

    omega: float = 1.0
    """
    Relaxation factor applied to projected Gauss-Seidel updates.
    Must be in the range `(0, 2]`. Defaults to `1.0`.
    """

    max_alternating_iterations: int = 24
    """
    Maximum number of outer SCC iterations alternating direct bilateral
    solves with projected inequality solves. Must be greater than zero.
    This schedule is also used when no bilateral constraints are present;
    in that case, the bilateral solve is skipped. APGD uses its own iteration
    budgets when no bilateral rows are present or Schur elimination is enabled.
    Defaults to `24`.
    """

    inequality_sweeps_per_iteration: int = 2
    """
    Number of projected Gauss-Seidel sweeps used for unilateral inequalities
    during each alternating SCC iteration. Contacts use graph-colored sweeps
    on CUDA. Unused by APGD. Must be greater than zero. Defaults to `2`.
    """

    use_schur_complement: bool | None = None
    """
    Whether to eliminate bilateral rows from the unilateral solve through a Schur complement.

    .. experimental::

        Schur elimination may change without prior notice. It requires the same
        resolved mode in every world. PGS adds response-matrix setup and storage;
        APGD applies the response using the factored bilateral operator.

    Defaults to ``None``, which enables elimination when the model contains
    bounded implicit-PD drives. Their effort rows can be strongly coupled to
    the bilateral joint rows, making alternating solves converge very slowly.
    Otherwise, ``None`` selects alternating solves. An explicit boolean
    overrides the automatic choice for the whole batch.

    Elimination stores per-world response matrices of bilateral rows times
    unilateral rows, which can multiply the solver's device memory for large
    batches of articulated robots with many contacts. Set ``False`` to trade
    drive accuracy for the smaller alternating workspace.
    """

    bilateral_solve_interval: int = 1
    """
    Number of alternating SCC iterations between repeated direct bilateral solves.
    This controls coupling when Schur elimination is disabled.
    Larger values trade coupling accuracy for fewer direct solves. Must be greater
    than zero. Defaults to `1`.
    """

    tangential_warmstart_scale: float = 0.97
    """
    Scale applied to cached tangential contact reactions before an SCC solve.
    Normal reactions remain fully warm-started. Must be in the range `[0, 1]`.
    Defaults to `0.97`.
    """

    bilateral_solver_type: Literal["LLTB", "LLTBRCM", "LDL"] = "LLTBRCM"
    """
    Direct linear solver used for the bilateral constraint block.
    Defaults to ``LLTBRCM``, the RCM-reordered semi-sparse Cholesky solver. Opt in to
    ``LDL`` for a block-sparse LDL transpose factorization with unit-lower L,
    explicit diagonal D, and one padded block per joint.
    MECA (minimum edge creation) is the default LDL block ordering. Set
    ``bilateral_solver_kwargs={"ordering": "rcm"}`` for Reverse Cuthill-McKee,
    or ``{"ordering": "meca"}`` to select the default explicitly.
    It requires a positive-definite matrix and uses no numerical pivoting.
    ``LLTB`` selects dense blocked Cholesky and
    ``LLTBRCM`` selects the RCM-reordered semi-sparse implementation.

    ``LLTBRCM`` pads each world's factor to a multiple of its 32-row tile, so
    worlds with very few bilateral rows store a larger factor than with
    ``LLTB``. Only ``LLTB`` enables the fused small-matrix inverse that sparse
    CUDA solves use without a Schur complement for at most 128 bilateral rows.
    """

    bilateral_solver_kwargs: dict[str, Any] = field(default_factory=dict)
    """
    Additional keyword arguments passed to the bilateral linear solver.
    Defaults to an empty dictionary.
    """

    detect_redundant_kinematics: bool = field(default=False, kw_only=True)
    """
    Whether to drop the numerically redundant kinematic joint constraints, e.g. of closed kinematic loops,
    which make the bilateral block singular and give its direct solve large internal-stress impulses.

    The kept rows still enforce all joint constraints, so the motion is unchanged. The dropped rows carry no
    impulse, up to the disagreement of their velocity targets with those of the kept rows, e.g. from the
    position errors of nearly redundant rows. The detection only runs for models with closed kinematic loops,
    but the kinematic rows of all models then skip the small diagonal floor of the bilateral block, which
    reduces the joint drift. Very complex mechanisms that pass through singular configurations can lose the
    closure of their loops. See :class:`RedundantRowShift` for details. Must be the same in all worlds.
    Defaults to `False`.
    """

    redundant_kinematics_pivot_threshold: float = field(default=1e-5, kw_only=True)
    """
    The relative pivot below which `detect_redundant_kinematics` drops a kinematic joint constraint.

    The relative pivot does not depend on the units or the scaling of the rows whose Delassus diagonal exceeds
    float32 epsilon, about 1.2e-7, and the default should not need to be changed. Must be the same in all
    worlds, and in the range (0, 1). Defaults to `1e-5`.
    """

    redundant_kinematics_update: Literal["once", "checked", "always"] = field(default="once", kw_only=True)
    """
    When `detect_redundant_kinematics` updates the dropped kinematic joint constraints.

    - `"once"`: Detect them at the default state of the model when creating the solver, and keep them, also
      across resets, or until the joints or the default pose change in the model. This skips the detection
      during steps, but the default state must not be singular, and the dropped rows are wrong at singular
      configurations, e.g. a straightened loop, where the rows that become redundant carry large internal
      stresses as without the detection.
    - `"checked"`: Check the dropped rows at every step, and repeat the detection in the worlds that fail.
    - `"always"`: Repeat the detection at every step, mostly useful for debugging.

    Must be the same in all worlds. Defaults to `"once"`.
    """

    warmstart_mode: Literal["none", "internal", "containers"] = "containers"
    """
    Warmstart mode to be used for the SCC solver.
    Uses the same choices as the other dual dynamics solvers. Defaults to `containers`.
    """

    contact_warmstart_method: Literal[
        "key_and_position",
        "geom_pair_net_force",
        "key_and_position_with_net_force_backup",
        "key_and_position_with_tangential_net_force",
        "key_and_position_with_net_force_backup_and_tangential_net_force",
    ] = "key_and_position_with_tangential_net_force"
    """
    The contact warmstart method used when `warmstart_mode` is `containers`.
    See :class:`WarmstarterContacts.Method` for available options.
    Defaults to `key_and_position_with_tangential_net_force`.
    """

    @override
    @staticmethod
    def register_custom_attributes(builder: ModelBuilder) -> None:
        """Register the SCC tuning fields on NewtonKaminoSccSceneAPI."""
        for name, (dtype, suffix) in _SCC_SCENE_SETTINGS.items():
            _register_scene_setting(builder, f"scc_{name}", dtype, f"newton:kamino:scc:{suffix}")
        # USD assets keep the schema's LLTB fallback even if Newton changes its runtime default.
        _register_scene_setting(builder, "scc_bilateral_solver_fallback", str, _SCC_BILATERAL_SOLVER_USD, fallback=True)

    @override
    @staticmethod
    def from_model(model: Model, *, use_scene_settings: bool = True, **kwargs: Any) -> SCCSolverConfig:
        """Creates a :class:`SCCSolverConfig` from model attributes if available.

        Args:
            model: The Newton model from which to parse configurations.
            use_scene_settings: Whether to read SCC-specific settings.
        """
        values = dict(kwargs)
        kamino_attrs = getattr(model, "kamino", None)
        if kamino_attrs is not None and hasattr(kamino_attrs, "max_solver_iterations"):
            max_alternating_iterations = int(kamino_attrs.max_solver_iterations.numpy()[0])
            if max_alternating_iterations >= 0:
                values["max_alternating_iterations"] = max_alternating_iterations
        if use_scene_settings:
            _apply_scc_scene_settings(model, values)
        return SCCSolverConfig(**values)

    @override
    def validate(self) -> None:
        """Validates the current values held by this config instance."""
        from ._src.solvers.common import WarmStartMode  # noqa: PLC0415
        from ._src.solvers.warmstart import WarmstarterContacts  # noqa: PLC0415

        if self.unilateral_solver not in {"pgs", "apgd"}:
            raise ValueError("`unilateral_solver` must be 'pgs' or 'apgd'.")
        if not isinstance(self.apgd, SCCAPGDConfig):
            raise TypeError("`apgd` must be an SCCAPGDConfig.")
        self.apgd.validate()
        if self.tolerance < 0.0:
            raise ValueError(f"Invalid tolerance: {self.tolerance}. Must be non-negative.")
        if self.regularization <= 0.0:
            raise ValueError(f"Invalid regularization: {self.regularization}. Must be greater than zero.")
        if self.omega <= 0.0 or self.omega > 2.0:
            raise ValueError(f"Invalid omega: {self.omega}. Must be in the range (0, 2].")
        if self.max_alternating_iterations <= 0:
            raise ValueError(
                f"Invalid maximum alternating iterations: {self.max_alternating_iterations}. "
                "Must be a positive integer."
            )
        if self.inequality_sweeps_per_iteration <= 0:
            raise ValueError(
                f"Invalid inequality sweeps per iteration: {self.inequality_sweeps_per_iteration}. "
                "Must be a positive integer."
            )
        if self.bilateral_solve_interval <= 0:
            raise ValueError(
                f"Invalid bilateral solve interval: {self.bilateral_solve_interval}. Must be a positive integer."
            )
        if self.tangential_warmstart_scale < 0.0 or self.tangential_warmstart_scale > 1.0:
            raise ValueError(
                f"Invalid tangential warmstart scale: {self.tangential_warmstart_scale}. Must be in the range [0, 1]."
            )
        if self.bilateral_solver_type not in {"LLTB", "LLTBRCM", "LDL"}:
            raise ValueError(
                f"Invalid bilateral solver type: {self.bilateral_solver_type}. Must be one of ['LLTB', 'LLTBRCM', 'LDL']."
            )
        if not 0.0 < self.redundant_kinematics_pivot_threshold < 1.0:
            raise ValueError(
                f"Invalid redundant kinematics pivot threshold: {self.redundant_kinematics_pivot_threshold}. "
                "Must be in the range (0, 1)."
            )
        if self.redundant_kinematics_update not in ("once", "checked", "always"):
            raise ValueError(
                f"Invalid redundant kinematics update: {self.redundant_kinematics_update}. "
                "Must be one of ['once', 'checked', 'always']."
            )
        WarmStartMode.from_string(self.warmstart_mode)
        WarmstarterContacts.Method.from_string(self.contact_warmstart_method)
        implemented_contact_warmstart_methods = {
            "key_and_position",
            "geom_pair_net_force",
            "key_and_position_with_net_force_backup",
            "key_and_position_with_tangential_net_force",
            "key_and_position_with_net_force_backup_and_tangential_net_force",
        }
        if self.contact_warmstart_method not in implemented_contact_warmstart_methods:
            raise ValueError(
                f"SCC contact warmstart method is not implemented: {self.contact_warmstart_method}. "
                f"Choose one of {sorted(implemented_contact_warmstart_methods)}."
            )

    @override
    def __post_init__(self):
        """Post-initialization to validate configurations."""
        self.validate()


@dataclass(kw_only=True)
class LOXSolverConfig:
    """A container to hold configurations for the LOX forward dynamics solver.

    .. experimental::

        The LOX backend, including all of its options, may change without
        following the normal deprecation policy. It supports rigid bodies
        and rod joints; deformable extensions are not supported.

    Unlike the PADMM and SCC backends, LOX advances kinematic bodies, and massless bodies
    whose only joints are free joints to the world, with their velocity in ``state_in.body_qd``.
    Bodies welded to a kinematic body move rigidly with it. LOX keeps speculative contacts
    regardless of :attr:`ConstrainedDynamicsConfig.cull_unreachable_contacts`.
    It solves its own primal problem, so ``sparse_dynamics`` and the linear solver and
    preconditioning settings of :class:`ConstrainedDynamicsConfig` only affect the dual
    problem of the optional solution metrics, and it always warm-starts from its containers.
    LOX bounds joint drift with :attr:`joint_max_correction`, :attr:`position_tolerance` and
    :attr:`rotation_tolerance`, so it ignores :attr:`ConstraintStabilizationConfig.alpha`.
    ``SolverKamino.Config.collect_solver_info`` collects the PADMM and SCC iteration logs; LOX
    reports its iterations and residuals through ``SolverKamino.status``.
    """

    max_iterations: int = 16
    """Maximum LOX splitting iterations per forward-dynamics solve."""

    use_graph_conditionals: bool = True
    """Whether to terminate LOX splitting with a device condition.

    Outside graph capture, this permits early termination through an eager
    :func:`warp.capture_while` loop. When disabled, the solver unrolls
    :attr:`max_iterations` iterations instead.

    Capturing the loop in a CUDA graph requires conditional graph nodes, i.e. a
    CUDA driver and a Warp build with CUDA 12.4 or newer. Disable this option
    to capture the solver with older drivers.
    """

    fixed_iterations: bool = False
    """Whether to skip convergence checks and run exactly :attr:`max_iterations`.

    This reduces per-iteration synchronization for throughput-oriented
    simulations. Failed projections still deactivate their worlds.
    """

    eliminate_fixed_world_islands: bool = True
    """Whether to eliminate fixed-joint tree islands attached to the world.

    Disable this to retain those bodies in the dynamic solve and compute their
    fixed-joint support reactions. Bodies marked with :attr:`newton.BodyFlags.KINEMATIC`
    remain prescribed, and the bodies welded to them move rigidly with them.
    """

    projection_sweeps_per_iteration: int = 5
    """Primary unilateral projection sweeps per splitting iteration.

    One colored Gauss--Seidel iteration visits every unilateral color; after
    these iterations, one global mass-split Jacobi sweep smooths the resulting
    impulses.
    """

    projection_acceleration: Literal["none", "nesterov", "anderson"] = "nesterov"
    """Acceleration applied to the body-space projection map.

    Both accelerate either the Jacobi or the colored Gauss--Seidel map.
    ``"nesterov"`` applies restarted Nesterov extrapolation after every sweep but
    the last. ``"anderson"`` applies one safeguarded Anderson direction after
    every sweep; it retains one direction and uses a delayed residual-growth
    safeguard.
    """

    projection_acceleration_recycle: bool = True
    """Whether the projection acceleration carries its state across LOX splitting iterations.

    Reuse is limited to one frozen LOX solve. Nesterov keeps its momentum and
    reaction history, and applies the extrapolation of the last sweep of a
    splitting iteration at the start of the next projection. Anderson
    keeps its direction: raw samples always restart when the projection
    right-hand side changes, and only secants formed under a single right-hand
    side are retained.
    """

    inertial_warmstart_fraction: float = 0.0
    """Fraction of the predicted velocity increment pre-applied to the initial LOX guess.

    Dynamic rigid bodies start from their step-start velocity plus this
    fraction of ``dt`` times the acceleration due to external forces, joint
    actuation, gravity, gyroscopic torques, and the contact, limit, and joint
    friction wrench of the previous time step. Zero starts from the step-start
    velocity; one starts from the velocity that the previous constraint wrench
    predicts, so that saturated sliding and rolling friction converge in about
    one iteration while that wrench is unchanged. Prescribed rigid twists are
    always used in full.
    """

    joint_max_correction: float = 1.0e-3
    """Largest joint residual corrected in one step [m or rad].

    Each structural joint row corrects the part of its begin-step residual beyond
    :attr:`position_tolerance` for a translation, or :attr:`rotation_tolerance` for a rotation,
    by at most this value, so that a large joint violation is recovered over several steps.
    Residuals within the tolerances are left to average out over the steps.
    """

    joint_proximal_relaxation: float = 0.0
    """Relaxation factor for exact candidate-pose structural joint residuals.

    Zero retains the frozen linear residual. Positive values relax a stored
    nonlinear residual correction of the three positional rows of fixed,
    revolute, and spherical joints toward their exact candidate-pose residual,
    expressed in the frozen joint frame, while reusing the frozen Jacobian,
    primal matrix, and factorization. The relaxation changes convergence speed
    without changing the nonlinear fixed point. The angular rows and the
    positional rows of the other joint types retain the frozen linear residual.
    """

    position_tolerance: float = 1.0e-5
    """Translational end-of-step convergence tolerance [m].

    Also the translational joint residual left uncorrected (see :attr:`joint_max_correction`).
    """

    rotation_tolerance: float = 1.0e-5
    """Rotational end-of-step convergence tolerance [rad].

    Also the rotational joint residual left uncorrected (see :attr:`joint_max_correction`).
    """

    velocity_tolerance: float = 1.0e-5
    """Velocity-space convergence tolerance [m/s or rad/s].

    Bounds the splitting residual, the actuator residuals, and the unilateral
    natural-map residuals mapped back to velocity by their Delassus scale.
    """

    selective_weights: bool = True
    """Whether to restrict proximal weights to unilateral-constraint incidence.

    When enabled, the LOX splitting operator applies its proximal metric only
    to rigid bodies incident to a unilateral constraint.
    """

    min_joint_penalty_ratio: float = 1.0e2
    """Smallest ratio of the seeded structural penalty to the effective mass of the lightest structural mode.

    The joint penalty seed gives each joint-connected component the penalty scale
    ``s = clamp(mu_max / mu_min, min_joint_penalty_ratio, max_joint_penalty_ratio) / mu_max``,
    with ``mu_min`` and ``mu_max`` the extreme eigenvalues of the effective-mass-normalized structural
    Delassus. ``s mu`` is the ratio of the penalty to the effective mass of the structural mode of
    eigenvalue ``mu``, so the ratio ``s mu_max`` of the lightest structural mode is the conditioning
    ``mu_max / mu_min`` of the structural Delassus, clamped to the two bounds. Within the bounds, the
    penalty matches the effective mass of the heaviest structural mode. Every component starts at the
    scale ``min_joint_penalty_ratio``, which components whose seed fails keep.
    """

    max_joint_penalty_ratio: float = 1.0e5
    """Largest ratio of the seeded structural penalty to the effective mass of the lightest structural mode.

    The penalty adds at most ``1 + max_joint_penalty_ratio`` to the conditioning of the smooth system.
    See :attr:`min_joint_penalty_ratio` for the seed of the penalty scale.
    """

    joint_penalty_seed_time_step: float = 1.0e-3
    """Reference time step [s] of the joint penalty seed made when the solver is constructed.

    The time step enters the smooth system only through the implicit drive inertia
    ``dt * k_d + dt^2 * k_p``, so the seed grows with it. The default sits below the time steps of
    typical simulations, which errs toward a softer penalty. Set it to the simulation time step to seed
    the penalty for that step. Model changes notified through :meth:`SolverKamino.notify_model_changed`
    that affect masses, armature or joint gains seed the penalty again at this time step.
    """

    projected_twist_fraction: float = 0.0
    """Fraction of the projected twist in the structural updates and in the accepted twist, in [0, 1].

    The accepted twist, which is integrated and written to the outputs, blends the projected
    twist with this weight and the smooth twist with its complement. The default of zero
    integrates the smooth twist and recovers the global-twist product-space ADMM update, like
    the other Kamino dynamics solvers. One integrates the projected twist and reconciles the
    structural reactions with it.
    """

    joint_warmstart_scale: float = 0.9
    """Fraction of the previous structural reaction used to warm-start the next time step."""

    contact_compliance: bool = False
    """Enable compliant contacts with the per-contact stiffness of Newton contacts.

    Contacts with a positive :attr:`~newton.Contacts.rigid_contact_stiffness` ``k``
    [N/m] become implicit spring-dampers with the damping ``d`` [N s/m] of
    :attr:`~newton.Contacts.rigid_contact_damping`: they add ``1 / (dt (k dt + d))``
    to their normal contact operator, recover the fraction ``k dt / (k dt + d)`` of
    their penetration per step, and ignore restitution. Other contacts, and contacts
    detected by Kamino's own collision pipelines, remain hard. :class:`~newton.CollisionPipeline`
    provides per-contact stiffness only for hydroelastic contacts.
    This option requires the LOX backend. For PADMM and SCC, use
    ``constraints.contact_compliance``, which also falls back to shape materials.
    """

    contact_proximal_regularization: float = 0.01
    """Relative proximal regularization of the local contact solves [dimensionless].

    The local solve of each rigid and spatial contact uses its Delassus block with the
    diagonal scaled by ``1 + contact_proximal_regularization``, so each local update moves by the
    least weighted change. The contact law keeps the mechanical response, so converged solutions
    satisfy the hard contact law. Zero disables the proximal terms, including the proximal warm start.
    """

    contact_proximal_warmstart_scale: float = 0.9
    """Scale of the warm-start contact reactions that the first iterations are pulled toward, in [0, 1].

    Applies to the rigid contacts without spatial friction, which carry a per-contact warm start.
    The iterations start from the full contact warm start. During the first splitting iterations,
    set by :attr:`contact_proximal_warmstart_window`, the local contact solves center their
    proximal term on this scale times the warm-start reaction, which steers the impulses of
    redundant contacts toward a smaller, more even distribution. The later iterations keep the
    proximal term of :attr:`contact_proximal_regularization` centered on the current iterate, so
    converged solutions satisfy the hard contact law.
    """

    contact_proximal_warmstart_window: float = 0.1
    """Fraction of :attr:`max_iterations` that pulls toward the scaled warm start, in [0, 1].

    The first ``ceil(contact_proximal_warmstart_window * max_iterations)`` splitting iterations
    center the proximal term of the rigid contacts without spatial friction on
    :attr:`contact_proximal_warmstart_scale` times their warm-start reaction. Zero disables the
    proximal warm start.
    """

    contact_implicit_restitution: bool = False
    """Whether each local contact solve decides the restitution of a speculative impact implicitly.

    Restitution applies either way. By default, the bounce target of each contact is fixed at the
    beginning of the step from its gap and impact velocity. When enabled, each local contact solve
    chooses between closing the speculative gap and bouncing from its current reaction-free normal
    velocity, with the beginning-of-step gap and impact velocity, which better preserves energy in
    speculative impacts.
    """

    contact_spatial_friction: bool = False
    """Enable coupled sliding, torsional, and rolling friction for every contact.

    .. deprecated:: 1.9
        Set :attr:`~newton.ModelBuilder.ShapeConfig.friction_mode` to a
        :class:`~newton.ShapeFrictionMode` with torsional or rolling friction
        on the shapes that need spatial friction instead; the solver then enables it
        automatically. When set, every contact keeps its torsional and rolling coefficients
        regardless of the shapes' friction modes.

    Uses shape ``mu_torsional`` and ``mu_rolling`` coefficients [m], mixed between the two
    shapes like the sliding friction for Newton contacts, and averaged for Kamino's unified pipeline.
    All friction components share one elliptic friction budget. Zero angular coefficients
    retain the 3D path.
    """

    contact_warmstart_method: Literal[
        "key_and_position",
        "geom_pair_net_force",
        "key_and_position_with_net_force_backup",
        "key_and_position_with_tangential_net_force",
        "key_and_position_with_net_force_backup_and_tangential_net_force",
    ] = "key_and_position"
    """Method used to warm-start contacts."""

    gauss_seidel_max_colors: int = 4
    """Maximum colors used by Gauss--Seidel unilateral projection.

    One selects mass-split Jacobi projection. Values greater than
    one process approximate colors sequentially while solving each color with
    mass-split Jacobi. The multi-color path uses the smaller of this value and
    its allocated
    unilateral capacity, retaining one inert internal color for an empty
    system. It finishes with one global Jacobi smoothing sweep.
    """

    weight_beta: float | None = 4.0
    """Largest eigenvalue of each body weight ``W`` relative to the free patch Schur complement of the body.

    The weight stays between the free complement and ``weight_beta`` times it, and at least
    :attr:`weight_sigma` times the geometric mean of the patch bounds. The cap keeps the consensus term
    from slowing the motions that stiff joints leave free, such as the translation of a whole
    articulation. ``None`` keeps the geometric mean, and one gives the free complement.
    """

    weight_sigma: float = 1.0e-3
    """Smallest fraction of the geometric mean of the patch bounds that the :attr:`weight_beta` cap keeps."""

    consensus_fraction: float = 0.5
    """Fraction ``alpha`` of the consensus penalty that the smooth solve takes implicitly, in [0, 1].

    Each iteration solves ``(A + alpha W) v = f + W (u + alpha p)``, projects ``p = Pi_W(v - u)``,
    and updates the splitting dual ``u <- u + p - v``. The dual ``u`` equals ``W^-1 J^T r``, the
    unilateral impulses in velocity units, so every fraction shares the fixed point
    ``A v = f + J^T r``. Zero gives a staggered solve, which keeps ``W`` as the projection metric
    only, and one gives ADMM.

    ``W`` takes for each body the matrix geometric mean of two ``6 x 6`` Schur complements of the body
    in the matrix of the body and its joint neighbors, which bound ``[(A^-1)_ii]^-1``: from below when
    each neighbor keeps only its joint to the body, and from above when the neighbors keep their full
    rows of ``A`` with the other bodies held fixed, capped by :attr:`weight_beta`.
    """

    @override
    @staticmethod
    def register_custom_attributes(builder: ModelBuilder) -> None:
        """Register LOX custom attributes supported by the Kamino USD schema.

        LOX-specific tuning options are currently Python-only. The shared
        ``max_solver_iterations`` attribute is registered by
        :class:`PADMMSolverConfig`.
        """

    @override
    @staticmethod
    def from_model(model: Model, **kwargs: dict[str, Any]) -> LOXSolverConfig:
        """Creates a :class:`LOXSolverConfig` from model attributes if available.

        Args:
            model: The Newton model from which to parse configurations.
        """
        cfg = LOXSolverConfig(**kwargs)
        kamino_attrs = getattr(model, "kamino", None)
        if kamino_attrs is not None and hasattr(kamino_attrs, "max_solver_iterations"):
            max_iterations = int(kamino_attrs.max_solver_iterations.numpy()[0])
            if max_iterations >= 0:
                cfg.max_iterations = max_iterations
        cfg.validate()
        return cfg

    @override
    def validate(self) -> None:
        """Validates the current values held by this config instance."""
        from ._src.solvers.warmstart import WarmstarterContacts  # noqa: PLC0415

        iteration_fields = {
            "max_iterations": self.max_iterations,
            "projection_sweeps_per_iteration": self.projection_sweeps_per_iteration,
        }
        for name, value in iteration_fields.items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"Invalid {name}: {value}. Must be an integer greater than or equal to one.")
        if not isinstance(self.use_graph_conditionals, bool):
            raise ValueError(f"Invalid use_graph_conditionals: {self.use_graph_conditionals}. Must be a boolean.")
        if not isinstance(self.fixed_iterations, bool):
            raise ValueError(f"Invalid fixed_iterations: {self.fixed_iterations}. Must be a boolean.")
        if not isinstance(self.eliminate_fixed_world_islands, bool):
            raise ValueError(
                f"Invalid eliminate_fixed_world_islands: {self.eliminate_fixed_world_islands}. Must be a boolean."
            )
        if not np.isfinite(self.joint_max_correction) or self.joint_max_correction <= 0.0:
            raise ValueError(f"Invalid joint_max_correction: {self.joint_max_correction}. Must be positive and finite.")
        if (
            not np.isfinite(self.joint_proximal_relaxation)
            or self.joint_proximal_relaxation < 0.0
            or self.joint_proximal_relaxation > 1.0
        ):
            raise ValueError(
                f"Invalid joint_proximal_relaxation: {self.joint_proximal_relaxation}. Must be in range [0, 1]."
            )
        if (
            not isinstance(self.gauss_seidel_max_colors, int)
            or isinstance(self.gauss_seidel_max_colors, bool)
            or self.gauss_seidel_max_colors < 1
        ):
            raise ValueError(
                f"Invalid gauss_seidel_max_colors: {self.gauss_seidel_max_colors}. "
                "Must be an integer greater than or equal to one."
            )
        if self.weight_beta is not None and not (np.isfinite(self.weight_beta) and self.weight_beta >= 1.0):
            raise ValueError(f"Invalid weight_beta: {self.weight_beta}. Must be None or at least one.")
        if not np.isfinite(self.weight_sigma) or not (0.0 <= self.weight_sigma <= 1.0):
            raise ValueError(f"Invalid weight_sigma: {self.weight_sigma}. Must be in range [0, 1].")
        if not np.isfinite(self.consensus_fraction) or not (0.0 <= self.consensus_fraction <= 1.0):
            raise ValueError(f"Invalid consensus_fraction: {self.consensus_fraction}. Must be in range [0, 1].")
        if not np.isfinite(self.min_joint_penalty_ratio) or self.min_joint_penalty_ratio <= 0.0:
            raise ValueError(
                f"Invalid min_joint_penalty_ratio: {self.min_joint_penalty_ratio}. Must be greater than zero."
            )
        if not np.isfinite(self.max_joint_penalty_ratio) or self.max_joint_penalty_ratio < self.min_joint_penalty_ratio:
            raise ValueError(
                f"Invalid max_joint_penalty_ratio: {self.max_joint_penalty_ratio}. "
                f"Must be at least min_joint_penalty_ratio ({self.min_joint_penalty_ratio})."
            )
        if not np.isfinite(self.joint_penalty_seed_time_step) or self.joint_penalty_seed_time_step <= 0.0:
            raise ValueError(
                f"Invalid joint_penalty_seed_time_step: {self.joint_penalty_seed_time_step}. Must be positive."
            )
        if self.projection_acceleration not in ("none", "nesterov", "anderson"):
            raise ValueError(
                f"Invalid projection_acceleration: {self.projection_acceleration}. "
                "Must be 'none', 'nesterov', or 'anderson'."
            )
        if not isinstance(self.projection_acceleration_recycle, bool):
            raise ValueError(
                f"Invalid projection_acceleration_recycle: {self.projection_acceleration_recycle}. Must be a boolean."
            )
        if (
            not np.isfinite(self.inertial_warmstart_fraction)
            or self.inertial_warmstart_fraction < 0.0
            or self.inertial_warmstart_fraction > 1.0
        ):
            raise ValueError(
                f"Invalid inertial_warmstart_fraction: {self.inertial_warmstart_fraction}. Must be in range [0, 1]."
            )

        if not np.isfinite(self.position_tolerance) or self.position_tolerance <= 0.0:
            raise ValueError(f"Invalid position_tolerance: {self.position_tolerance}. Must be greater than zero.")
        if not np.isfinite(self.rotation_tolerance) or self.rotation_tolerance <= 0.0:
            raise ValueError(f"Invalid rotation_tolerance: {self.rotation_tolerance}. Must be greater than zero.")
        if not np.isfinite(self.velocity_tolerance) or self.velocity_tolerance <= 0.0:
            raise ValueError(f"Invalid velocity_tolerance: {self.velocity_tolerance}. Must be greater than zero.")
        if not isinstance(self.selective_weights, bool):
            raise ValueError(f"Invalid selective_weights: {self.selective_weights}. Must be a boolean.")
        if (
            not np.isfinite(self.projected_twist_fraction)
            or self.projected_twist_fraction < 0.0
            or self.projected_twist_fraction > 1.0
        ):
            raise ValueError(
                f"Invalid projected_twist_fraction: {self.projected_twist_fraction}. Must be in range [0, 1]."
            )
        if not np.isfinite(self.contact_proximal_regularization) or self.contact_proximal_regularization < 0.0:
            raise ValueError(
                f"Invalid contact_proximal_regularization: {self.contact_proximal_regularization}. Must be non-negative."
            )
        if (
            not np.isfinite(self.contact_proximal_warmstart_scale)
            or self.contact_proximal_warmstart_scale < 0.0
            or self.contact_proximal_warmstart_scale > 1.0
        ):
            raise ValueError(
                f"Invalid contact_proximal_warmstart_scale: {self.contact_proximal_warmstart_scale}. "
                "Must be in range [0, 1]."
            )
        if (
            not np.isfinite(self.contact_proximal_warmstart_window)
            or self.contact_proximal_warmstart_window < 0.0
            or self.contact_proximal_warmstart_window > 1.0
        ):
            raise ValueError(
                f"Invalid contact_proximal_warmstart_window: {self.contact_proximal_warmstart_window}. "
                "Must be in range [0, 1]."
            )
        if (
            not np.isfinite(self.joint_warmstart_scale)
            or self.joint_warmstart_scale < 0.0
            or self.joint_warmstart_scale > 1.0
        ):
            raise ValueError(f"Invalid joint_warmstart_scale: {self.joint_warmstart_scale}. Must be in range [0, 1].")
        for name in ("contact_compliance", "contact_implicit_restitution", "contact_spatial_friction"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"Invalid {name}: {getattr(self, name)}. Must be a boolean.")
        WarmstarterContacts.Method.from_string(self.contact_warmstart_method)
        implemented_contact_warmstart_methods = {
            "key_and_position",
            "geom_pair_net_force",
            "key_and_position_with_net_force_backup",
            "key_and_position_with_tangential_net_force",
            "key_and_position_with_net_force_backup_and_tangential_net_force",
        }
        if self.contact_warmstart_method not in implemented_contact_warmstart_methods:
            raise ValueError(
                f"LOX contact warmstart method is not implemented: {self.contact_warmstart_method}. "
                f"Choose one of {sorted(implemented_contact_warmstart_methods)}."
            )

    @override
    def __post_init__(self):
        """Post-initialization to validate configurations."""
        self.validate()


@dataclass
class ForwardKinematicsSolverConfig:
    """
    A container to hold configurations for the Gauss-Newton forward kinematics solver used for state resets.
    """

    tolerance: float = 1e-6
    """
    Maximal absolute kinematic constraint value that is acceptable at the solution.
    This setting can be altered after the solver's construction (but will get baked in captured graphs).
    Defaults to `1e-6`.
    """

    max_newton_iterations: int = 30
    """
    Maximal number of Gauss-Newton iterations.
    This setting can be altered after the solver's construction (but will get baked in captured graphs).
    Defaults to `30`.
    """

    max_line_search_iterations: int = 20
    """
    Maximal line search iterations in the inner loop.
    This setting can be altered after the solver's construction (but will get baked in captured graphs).
    Defaults to `20`.
    """

    reset_state: bool = True
    """
    Whether to reset the state before the FK solve, using the reference state of the system as initial guess.
    If False, the current body poses are used as initial guess, which often leads to faster convergence
    when solving forward kinematics along a trajectory (as opposed to isolated poses).
    This setting can be altered after the solver's construction (but will get baked in captured graphs).
    Defaults to `True`.
    """

    add_axis_joints: bool = True
    """
    Whether to automatically add axis joints to take out superfluous DoFs at tie rods (i.e. bodies
    between two passive spherical or gimbal joints, that may rotate freely about the connecting axis),
    that otherwise render the FK problem ill-posed.
    Defaults to `True`.
    """

    use_incremental_solve: bool = True
    """
    Whether to automatically split large steps in actuator coordinates into smaller steps
    in the FK solve, to improve the solver's robustness for a mild added cost.
    Defaults to `True`.
    """

    max_linear_incremental_step: float = 0.05
    """
    If incremental solve is enabled, maximal allowed step in linear actuator coordinates
    per solver iteration, in meters. A lower value results in more incremental steps.
    Defaults to `0.05`.
    """

    max_angular_incremental_step: float = math.radians(10.0)
    """
    If incremental solve is enabled, maximal allowed step in angular actuator coordinates
    per solver iteration, in radians. A lower value results in more incremental steps.
    Defaults to `math.radians(10.0)`, i.e. 10 degrees.
    """

    use_regularization: bool = False
    """
    Whether to regularize the FK problem by trying to preserve the rigid body poses with a small weight.
    This might result in constraint violations of the order of the regularization weight, but allows to
    tackle systems with solution sub-spaces, in particular underactuated systems.

    Important note: the default tolerance of 1e-6 may not be reachable if regularization is enabled,
    using 1e-5 instead is recommended in most cases.

    For systems that are only underactuated due to tie rods being free to rotate about their own axis,
    enabling `add_axis_joints` is recommended instead.

    Defaults to `False`.
    """

    regularization_weight: float = 1e-5
    """
    Weight applied to the rigid body pose least-squares regularizer, if regularization is enabled.
    This setting can be altered after the solver's construction (but will get baked in captured graphs).
    Defaults to `1e-5`.
    """

    use_sparsity: bool = False
    """
    Whether to use sparse Jacobian and solver; else dense versions are used (recommended for most systems).
    Defaults to `False`.
    """

    preconditioner: Literal["none", "jacobi_diagonal", "jacobi_block_diagonal"] = "jacobi_block_diagonal"
    """
    Preconditioner to use for the Conjugate Gradient solver if sparsity is enabled.
    Defaults to `jacobi_block_diagonal`.
    """

    use_adaptive_cg_tolerance: bool = True
    """
    Whether to use an adaptive tolerance strategy for the Conjugate Gradient solver if sparsity
    is enabled, which reduces the number of CG iterations in most cases.
    This setting can be altered after the solver's construction (but will get baked in captured graphs).
    Defaults to `True`.
    """

    @override
    @staticmethod
    def register_custom_attributes(builder: ModelBuilder) -> None:
        """
        Registers custom attributes for the FK solver configurations with the given builder.

        Note: Currently, this class does not have any custom attributes registered,
        as only those supported by the Kamino USD scene API have been included. More
        will be added in the future as latter is being developed.

        Args:
            builder: The model builder instance with which to register the custom attributes.
        """
        pass  # TODO: Add custom attributes for the FK solver when supported by the Kamino USD scene API

    @override
    @staticmethod
    def from_model(model: Model, **kwargs: dict[str, Any]) -> ForwardKinematicsSolverConfig:
        """
        Creates a :class:`ForwardKinematicsSolverConfig` by attempting
        to parse custom attributes from a :class:`Model` if available.

        Args:
            model: The Newton model from which to parse configurations.
        """
        cfg = ForwardKinematicsSolverConfig(**kwargs)

        # TODO: Implement these

        # Return the fully constructed config with configurations
        # parsed from the model's custom attributes if available,
        # otherwise using defaults or provided kwargs.
        return cfg

    @override
    def validate(self) -> None:
        """
        Validates the current values held by the :class:`ForwardKinematicsSolverConfig` instance.
        """
        # Import here to avoid module-level imports and circular dependencies
        from ._src.solvers.fk import ForwardKinematicsSolver  # noqa: PLC0415

        # Ensure that the enum-valued parameters are valid options
        ForwardKinematicsSolver.PreconditionerType.from_string(self.preconditioner)

        # Ensure that the integer and float parameters are within valid ranges
        if self.max_newton_iterations <= 0:
            raise ValueError("`max_newton_iterations` must be positive.")
        if self.max_line_search_iterations <= 0:
            raise ValueError("`max_line_search_iterations` must be positive.")
        if self.tolerance <= 0.0:
            raise ValueError("`tolerance` must be positive.")
        if self.max_linear_incremental_step <= 0.0:
            raise ValueError("`max_linear_incremental_step` must be positive.")
        if self.max_angular_incremental_step <= 0.0:
            raise ValueError("`max_angular_incremental_step` must be positive.")
        if self.regularization_weight < 0.0:
            raise ValueError("`regularization_weight` must be non-negative.")

    @override
    def __post_init__(self):
        """Post-initialization to validate configurations."""
        self.validate()


@dataclass
class MaterialManagerConfig(ConfigBase):
    """
    A container to hold configurations for the internal material manager and material property mixing.
    """

    friction_mix_mode: Literal["average", "multiply", "max", "min", "geometric_average"] = "average"
    """
    The mixing mode to use for friction.\n
    Defaults to `average`.
    """

    restitution_mix_mode: Literal["average", "multiply", "max", "min", "geometric_average"] = "min"
    """
    The mixing mode to use for restitution.\n
    Defaults to `min`.
    """

    @override
    @staticmethod
    def register_custom_attributes(builder: ModelBuilder) -> None:
        """
        Registers custom attributes for the MaterialManagerConfig with the given builder.

        Note: Currently, this class does not have any custom attributes registered,
        as only those supported by the Kamino USD scene API have been included. More
        will be added in the future as latter is being developed.

        Args:
            builder: The model builder instance with which to register the custom attributes.
        """
        pass  # TODO: Add custom attributes for the MaterialManager when supported by the Kamino USD scene API

    @override
    @staticmethod
    def from_model(model: Model, **kwargs: dict[str, Any]) -> MaterialManagerConfig:
        """
        Creates a :class:`MaterialManagerConfig` by attempting to
        parse custom attributes from a :class:`Model` if available.

        Args:
            model: The Newton model from which to parse configurations.
        """
        # Return the fully constructed config with configurations
        # parsed from the model's custom attributes if available,
        # otherwise using defaults or provided kwargs.
        return MaterialManagerConfig(**kwargs)

    @override
    def validate(self) -> None:
        """
        Validates the current values held by the :class:`MaterialManagerConfig` instance.
        """
        # Import here to avoid module-level imports and circular dependencies
        from ._src.core.materials import MaterialMixMode  # noqa: PLC0415

        # Ensure that the enum-valued parameters are valid options
        MaterialMixMode.from_string(self.friction_mix_mode)
        MaterialMixMode.from_string(self.restitution_mix_mode)

    @override
    def __post_init__(self):
        """Post-initialization to validate configurations."""
        self.validate()
