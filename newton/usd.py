# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Utilities for working with the Universal Scene Description (USD) format.

This module provides low-level USD utility helpers, the public schema resolver
types used by :meth:`newton.ModelBuilder.add_usd`, and the rigid-body mass
resolution that importers share.
"""

# ==================================================================================
# USD utility functions
# ==================================================================================
from ._src.usd.utils import (
    DEFORMABLE_LEGACY_NAMESPACES,
    find_deformable_visual_prims,
    find_tetmesh_prims,
    get_attribute,
    get_attributes_in_namespace,
    get_custom_attribute_declarations,
    get_custom_attribute_values,
    get_deformable_bind_pose,
    get_float,
    get_gprim_axis,
    get_mesh,
    get_physics_scenes,
    get_quat,
    get_scale,
    get_tetmesh,
    get_transform,
    has_applied_api_schema,
    has_attribute,
    type_to_warp,
    value_to_warp,
)
from ._src.usd.validation import validate_cable_curves, validate_cloth_mesh, validate_tetmesh

__all__ = [
    "DEFORMABLE_LEGACY_NAMESPACES",
    "find_deformable_visual_prims",
    "find_tetmesh_prims",
    "get_attribute",
    "get_attributes_in_namespace",
    "get_custom_attribute_declarations",
    "get_custom_attribute_values",
    "get_deformable_bind_pose",
    "get_float",
    "get_gprim_axis",
    "get_mesh",
    "get_physics_scenes",
    "get_quat",
    "get_scale",
    "get_tetmesh",
    "get_transform",
    "has_applied_api_schema",
    "has_attribute",
    "type_to_warp",
    "validate_cable_curves",
    "validate_cloth_mesh",
    "validate_tetmesh",
    "value_to_warp",
]


# ==================================================================================
# USD schema resolution
# ==================================================================================

from ._src.usd.schema_resolver import (
    PrimType,
    SchemaResolver,
)
from ._src.usd.schemas import (
    SchemaResolverMjc,
    SchemaResolverNewton,
    SchemaResolverPhysx,
)

__all__ += [
    "PrimType",
    "SchemaResolver",
    "SchemaResolverMjc",
    "SchemaResolverNewton",
    "SchemaResolverPhysx",
]


# ==================================================================================
# USD mass properties
# ==================================================================================

from ._src.usd._body_mass import (  # noqa: E402
    MassAPIValues,
    MassInputBody,
    MassInputCollider,
    resolve_mass_properties,
)

__all__ += [
    "MassAPIValues",
    "MassInputBody",
    "MassInputCollider",
    "resolve_mass_properties",
]
