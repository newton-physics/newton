.. SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

newton.usd
==========

Utilities for working with the Universal Scene Description (USD) format.

This module provides low-level USD utility helpers, the public schema resolver
types used by :meth:`newton.ModelBuilder.add_usd`, and the rigid-body mass
resolution that importers share.

.. py:module:: newton.usd
.. currentmodule:: newton.usd

.. rubric:: Classes

.. autosummary::
   :toctree: _generated
   :nosignatures:

   MassAPIValues
   MassInputBody
   MassInputCollider
   PrimType
   SchemaResolver
   SchemaResolverMjc
   SchemaResolverNewton
   SchemaResolverPhysx

.. rubric:: Functions

.. autosummary::
   :toctree: _generated
   :signatures: long

   find_deformable_visual_prims
   find_tetmesh_prims
   get_attribute
   get_attributes_in_namespace
   get_custom_attribute_declarations
   get_custom_attribute_values
   get_deformable_bind_pose
   get_float
   get_gprim_axis
   get_mesh
   get_physics_scenes
   get_quat
   get_scale
   get_tetmesh
   get_transform
   has_applied_api_schema
   has_attribute
   resolve_mass_properties
   type_to_warp
   validate_cable_curves
   validate_cloth_mesh
   validate_tetmesh
   value_to_warp

.. rubric:: Constants

.. list-table::
   :header-rows: 1

   * - Name
     - Value
   * - ``DEFORMABLE_LEGACY_NAMESPACES``
     - ``('omniphysics', 'physxDeformableBody')``
