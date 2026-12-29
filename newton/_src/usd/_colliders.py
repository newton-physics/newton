# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Add rigid USD colliders and approximate their meshes."""

from __future__ import annotations

import logging
import math
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

from ..core import quat_between_axes
from ..core.types import Axis
from ..exceptions import NewtonWarning
from ..geometry import ShapeFlags
from ..sim.builder import ModelBuilder
from ..solvers.mujoco.constants import SOLREF_MODE_RAW
from . import utils as usd
from ._body_mass import MassInputCollider, _quat_matrix
from ._collision_filters import _collect_filtered_pairs
from ._mass_properties import _is_enabled_collider, _read_mass_api
from ._resolution_policy import (
    _resolve_mesh_inertia,
    _resolve_physics_material,
    _resolve_shape_contact,
    _resolve_shape_friction_mode,
    _resolve_shape_hydroelastic,
    _resolve_shape_offsets,
    _resolve_shape_sdf,
    _resolve_shape_shell,
)
from .schema_resolver import PrimType
from .schemas import SchemaResolverMjc, SchemaResolverNewton, SchemaResolverPhysx

if TYPE_CHECKING:
    from pxr import Usd, UsdGeom, UsdPhysics

    from ..sim.enums import ShapeFrictionMode
    from ._resolution_policy import _PhysicsMaterial
    from ._visuals import _UsdVisuals
    from .schema_resolver import SchemaResolverManager

logger = logging.getLogger(__name__)

# Schema resolvers whose values depend only on attributes authored on the queried prim.
_PRIM_LOCAL_RESOLVERS = (SchemaResolverNewton, SchemaResolverPhysx, SchemaResolverMjc)


@dataclass(frozen=True)
class _ColliderProperties:
    """Collider properties resolved from attributes authored on the collider prim itself."""

    enabled: bool
    margin: float
    gap: float
    contact: dict[str, Any]
    friction_mode: ShapeFrictionMode
    sdf: Any
    is_hydroelastic: bool
    kh: float
    is_solid: bool
    inertia_margin: float
    shell_thickness: float | None
    maxhullvert: int | None = None
    approximation: str | None = None
    mesh_inertia: str | None = None
    mesh_inertia_maxhullvert: int = 0


def _parse_colliders(
    *,
    builder: ModelBuilder,
    stage: Usd.Stage,
    xform_cache: UsdGeom.XformCache,
    ret_dict: dict[Any, Any],
    R: SchemaResolverManager,
    visuals: _UsdVisuals,
    collider_masses: list[MassInputCollider],
    material_specs: dict[str, _PhysicsMaterial],
    default_shape_density: float,
    path_body_map: dict[str, int],
    path_shape_map: dict[str, int],
    path_shape_scale: dict[str, wp.vec3],
    builder_custom_attr_shape: list[ModelBuilder.CustomAttribute],
    bodies_with_visual_shapes: set[int],
    incoming_world_xform: wp.transform,
    usd_axis_to_axis: dict[UsdPhysics.Axis, Axis],
    imported_rigid_collider_groups: dict[str, tuple[str, ...]],
    ignore_paths: list[str],
    load_visual_shapes: bool,
    hide_collision_shapes: bool,
    force_show_colliders: bool,
    mesh_maxhullvert: int,
    skip_mesh_approximation: bool,
    collect_schema_attrs: bool,
    legacy_margin_gap: bool,
    verbose: bool,
    warn_invalid_desc: Callable[[Any, Any], bool],
    authored_filtered_path_pairs: set[tuple[str, str]],
    _is_uniform_scale: Callable[[Any], bool],
    _UNMATERIALED_VISUAL_COLOR: tuple[float, float, float],
) -> None:
    """Add colliders in descriptor order using the importer's shared maps and helpers."""
    from pxr import UsdPhysics, UsdShade

    def _get_physics_material(material_path: str) -> _PhysicsMaterial:
        """Resolve and cache bound materials outside the selected import range."""
        if material_path in material_specs:
            return material_specs[material_path]

        # Native collider descriptors retain binding targets outside root_path,
        # but that range's material descriptors do not include those targets.
        external = usd.load_physics_from_range(stage, [material_path])
        paths, descriptors = external.get(UsdPhysics.ObjectType.RigidBodyMaterial, ((), ()))
        for path, descriptor in zip(paths, descriptors, strict=False):
            if str(path) != material_path or warn_invalid_desc(path, descriptor):
                continue
            material = _resolve_physics_material(
                stage.GetPrimAtPath(path),
                descriptor,
                R,
                builder.default_shape_cfg,
                default_shape_density=default_shape_density,
                verbose=verbose,
            )
            material_specs[material_path] = material
            return material

        raise ValueError(
            f"Collider references physics material '{material_path}', but that target could not be parsed."
        )

    # mapping from physics:approximation attribute (lower case) to remeshing method
    approximation_to_remeshing_method = {
        "convexdecomposition": "coacd",
        "convexhull": "convex_hull",
        "boundingsphere": "bounding_sphere",
        "boundingcube": "bounding_box",
        "meshsimplification": "quadratic",
    }
    # Group colliders with the same approximation settings.
    remeshing_queue: dict[tuple[str, tuple[tuple[str, Any], ...]], list[int]] = {}

    # Instance proxies of one USD prototype prim author identical collider attributes, so
    # resolve them once per prototype prim, shape type, and bound physics material.
    # Values hold the first instance path, whose collected schema attributes are shared.
    instance_properties: dict[tuple[str, Any, str], tuple[str, _ColliderProperties]] = {}
    # Built-in resolvers read only the collider prim's own attributes; a custom resolver may read
    # ancestors, which differ per instance, so its colliders are resolved per instance proxy.
    share_instance_properties = all(type(resolver) in _PRIM_LOCAL_RESOLVERS for resolver in R.resolvers)
    # Colliders under one instance or body share their ancestors' authored scale products.
    authored_scale_cache: dict[Any, tuple[Any, bool]] = {}

    # Approximated colliders whose prim is viewport geometry, and which therefore keep
    # their authored topology as a visual shape. See the approximation pass below.
    approximated_viewport_shapes: set[int] = set()

    # Native shape descriptors can omit inherited materials (OpenUSD #4309).
    # Keep the prim and mass record index for one batched binding lookup below.
    missing_material_prims: list[Usd.Prim] = []
    missing_material_indices: list[int] = []
    body_rotations = None
    for key, value in ret_dict.items():
        if key in {
            UsdPhysics.ObjectType.CubeShape,
            UsdPhysics.ObjectType.SphereShape,
            UsdPhysics.ObjectType.CapsuleShape,
            UsdPhysics.ObjectType.CylinderShape,
            UsdPhysics.ObjectType.ConeShape,
            UsdPhysics.ObjectType.MeshShape,
            UsdPhysics.ObjectType.PlaneShape,
        }:
            paths, shape_specs = value
            for xpath, shape_spec in zip(paths, shape_specs, strict=False):
                if warn_invalid_desc(xpath, shape_spec):
                    continue
                path = str(xpath)
                if any(re.match(p, path) for p in ignore_paths):
                    continue
                prim = stage.GetPrimAtPath(xpath)
                # Deformable-owned meshes never reach this loop: the scout excludes them
                # from the native parse. A sim-API mesh seen here was deliberately left
                # rigid (e.g. its body API conflicts with RigidBodyAPI), so import it.
                shape_already_added = path in path_shape_map
                body_path = str(shape_spec.rigidBody)
                if verbose:
                    logger.info("collision shape %s (%s), body = %s", prim.GetPath(), prim.GetTypeName(), body_path)
                body_id = path_body_map.get(body_path, -1)
                scale = usd._get_scale(
                    prim, local=False, xform_cache=xform_cache, authored_scale_cache=authored_scale_cache
                )
                collision_group = builder.default_shape_cfg.collision_group
                collision_groups = tuple(sorted(str(group) for group in shape_spec.collisionGroups))
                material = material_specs[""]
                material_path = ""
                has_shape_material = len(shape_spec.materials) >= 1
                if has_shape_material:
                    if len(shape_spec.materials) > 1 and verbose:
                        logger.warning(
                            "More than one material found on shape at '%s'.\nUsing only the first one.", path
                        )
                    material_path = str(shape_spec.materials[0])
                    material = _get_physics_material(material_path)
                    if verbose:
                        logger.info(
                            "\tMaterial of '%s':\tfriction: %s,\ttorsional friction: %s,\trolling friction: "
                            "%s,\trestitution: %s,\tdensity: %s",
                            path,
                            material.dynamicFriction,
                            material.torsionalFriction,
                            material.rollingFriction,
                            material.restitution,
                            material.density,
                        )
                elif verbose:
                    logger.info("No material found for shape at '%s'.", path)

                # Extract custom attributes for this shape
                shape_custom_attrs = usd.get_custom_attribute_values(
                    prim, builder_custom_attr_shape, context={"builder": builder}
                )
                # Instance proxies of one prototype prim author identical collider attributes.
                collider_properties = None
                cache_key = None
                if share_instance_properties and prim.IsInstanceProxy():
                    cache_key = (str(prim.GetPrimInPrototype().GetPath()), key, material_path)
                    cached = instance_properties.get(cache_key)
                    if cached is not None:
                        source_path, collider_properties = cached
                        R.share_collected_attrs(source_path, path)
                if collider_properties is None:
                    if collect_schema_attrs:
                        R.collect_prim_attrs(prim)
                    margin_val, gap_val = _resolve_shape_offsets(
                        prim, R, builder.default_shape_cfg, legacy_margin_gap=legacy_margin_gap, verbose=verbose
                    )
                    sdf = _resolve_shape_sdf(prim, R, builder.default_shape_cfg, verbose=verbose)
                    is_mesh = key == UsdPhysics.ObjectType.MeshShape
                    is_hydroelastic, kh = _resolve_shape_hydroelastic(
                        prim, R, builder.default_shape_cfg, sdf, is_mesh=is_mesh, verbose=verbose
                    )
                    shape_is_solid, inertia_margin, shell_thickness_val = _resolve_shape_shell(prim, R, margin_val)
                    mesh_properties = {}
                    if is_mesh:
                        mesh_properties["maxhullvert"] = R.get_value(
                            prim,
                            prim_type=PrimType.SHAPE,
                            key="max_hull_vertices",
                            default=mesh_maxhullvert,
                            verbose=verbose,
                        )
                        mesh_properties["approximation"] = usd.get_attribute(prim, "physics:approximation", None)
                        mesh_inertia, inertia_hullvert = _resolve_mesh_inertia(prim, R, verbose=verbose)
                        if mesh_inertia is not None:
                            shape_is_solid = mesh_inertia != "shell"
                            inertia_margin = margin_val
                            shell_thickness_val = None
                        mesh_properties["mesh_inertia"] = mesh_inertia
                        mesh_properties["mesh_inertia_maxhullvert"] = inertia_hullvert
                    contact = _resolve_shape_contact(
                        prim,
                        R,
                        material,
                        builder.default_shape_cfg,
                        verbose=verbose,
                        raw_solref=shape_custom_attrs.get("mujoco:solref_mode") == SOLREF_MODE_RAW,
                    )
                    friction_mode = _resolve_shape_friction_mode(
                        prim, R, material, builder.default_shape_cfg, contact, shape_custom_attrs, verbose=verbose
                    )
                    collider_properties = _ColliderProperties(
                        enabled=_is_enabled_collider(prim),
                        margin=margin_val,
                        gap=gap_val,
                        contact=contact,
                        friction_mode=friction_mode,
                        sdf=sdf,
                        is_hydroelastic=is_hydroelastic,
                        kh=kh,
                        is_solid=shape_is_solid,
                        inertia_margin=inertia_margin,
                        shell_thickness=shell_thickness_val,
                        **mesh_properties,
                    )
                    if cache_key is not None:
                        instance_properties[cache_key] = (path, collider_properties)
                collider_is_enabled = collider_properties.enabled

                local_xform = wp.transform(shape_spec.localPos, usd.value_to_warp(shape_spec.localRot))
                if body_id == -1:
                    shape_xform = incoming_world_xform * local_xform
                else:
                    shape_xform = local_xform
                # The friction mode carries mjc:condim; the deprecated mujoco:condim stays unset.
                shape_custom_attrs.pop("mujoco:condim", None)
                margin_val, gap_val = collider_properties.margin, collider_properties.gap

                has_body_visual_shapes = load_visual_shapes and body_id in bodies_with_visual_shapes
                material_props = visuals.get_material_props_cached(prim)

                # Explicit hide_collision_shapes overrides drawability:
                # if the body already has visual shapes, hide its colliders unconditionally.
                hide_collider_for_body = hide_collision_shapes and has_body_visual_shapes
                # A collider is drawn when USD says it is drawn: ``purpose`` resolving to
                # ``default``/``proxy`` and the prim not being invisible. Not because a
                # render material happens to be bound, and not because nothing else in the
                # scene is visible -- an asset whose geometry is all ``guide`` has no render
                # geometry, and an empty viewport is the honest result of that. Reach for
                # ``force_show_colliders`` to inspect such a scene.
                collider_is_visible = (
                    force_show_colliders or visuals.is_viewport_drawn(prim)
                ) and not hide_collider_for_body
                # Approximating a viewport-drawn collider splits off its authored topology
                # as a visual shape (see the approximation pass below). That copy is subject
                # to ``hide_collision_shapes`` as well, so that the flag does not turn into a
                # no-op for exactly those colliders that carry ``physics:approximation``.
                splits_off_visual_copy = (
                    load_visual_shapes and visuals.is_viewport_drawn(prim) and not hide_collider_for_body
                )

                shape_contact = collider_properties.contact

                shape_color = material_props.get("color")
                carries_texture = material_props.get("texture") is not None and key == UsdPhysics.ObjectType.MeshShape
                if shape_color is None and not carries_texture and collider_is_visible:
                    shape_color = _UNMATERIALED_VISUAL_COLOR

                sdf = collider_properties.sdf
                has_sdf_api = sdf.has_api
                sdf_max_resolution = sdf.max_resolution
                sdf_narrow_band_range = sdf.narrow_band_range
                sdf_target_voxel_size = sdf.target_voxel_size
                sdf_texture_format = sdf.texture_format
                sdf_padding = sdf.padding
                is_hydroelastic, kh = collider_properties.is_hydroelastic, collider_properties.kh
                shape_is_solid = collider_properties.is_solid
                inertia_margin = collider_properties.inertia_margin
                shell_thickness_val = collider_properties.shell_thickness

                if shape_already_added:
                    builder.shape_collision_group[path_shape_map[path]] = collision_group
                    imported_rigid_collider_groups[path] = collision_groups
                    if verbose:
                        logger.info("Shape at %s already added; skipping duplicate geometry.", path)
                    continue

                shape_params = {
                    "body": body_id,
                    "xform": shape_xform,
                    "cfg": ModelBuilder.ShapeConfig(
                        **shape_contact,
                        friction_mode=collider_properties.friction_mode,
                        margin=inertia_margin,
                        gap=gap_val,
                        # Body mass is resolved after all colliders are added; see _body_mass.
                        density=0.0,
                        collision_group=collision_group,
                        is_visible=collider_is_visible,
                        has_shape_collision=collider_is_enabled,
                        has_particle_collision=collider_is_enabled,
                        sdf_max_resolution=sdf_max_resolution,
                        sdf_narrow_band_range=sdf_narrow_band_range,
                        sdf_target_voxel_size=sdf_target_voxel_size,
                        sdf_texture_format=sdf_texture_format,
                        sdf_padding=sdf_padding,
                        is_hydroelastic=is_hydroelastic,
                        kh=kh,
                        is_solid=shape_is_solid,
                    ),
                    "label": path,
                    "custom_attributes": shape_custom_attrs,
                    "color": shape_color,
                }
                if collider_is_visible:
                    if material_props.get("color") is not None and material_props.get("texture") is None:
                        shape_params["color"] = material_props["color"]
                    if material_props.get("opacity") is not None:
                        shape_params["opacity"] = material_props["opacity"]
                # print(path, shape_params)
                if key == UsdPhysics.ObjectType.CubeShape:
                    hx, hy, hz = shape_spec.halfExtents
                    shape_id = builder.add_shape_box(
                        **shape_params,
                        hx=hx,
                        hy=hy,
                        hz=hz,
                    )
                elif key == UsdPhysics.ObjectType.SphereShape:
                    if not _is_uniform_scale(scale):
                        logger.warning("Non-uniform scaling of spheres is not supported, at %s.", path)
                    radius = shape_spec.radius
                    shape_id = builder.add_shape_sphere(
                        **shape_params,
                        radius=radius,
                    )
                elif key == UsdPhysics.ObjectType.CapsuleShape:
                    # Apply axis rotation to transform
                    axis = int(shape_spec.axis)
                    shape_params["xform"] = wp.transform(
                        shape_params["xform"].p, shape_params["xform"].q * quat_between_axes(Axis.Z, axis)
                    )
                    radius = shape_spec.radius
                    half_height = shape_spec.halfHeight
                    shape_id = builder.add_shape_capsule(
                        **shape_params,
                        radius=radius,
                        half_height=half_height,
                    )
                elif key == UsdPhysics.ObjectType.CylinderShape:
                    # Apply axis rotation to transform
                    axis = int(shape_spec.axis)
                    shape_params["xform"] = wp.transform(
                        shape_params["xform"].p, shape_params["xform"].q * quat_between_axes(Axis.Z, axis)
                    )
                    radius = shape_spec.radius
                    half_height = shape_spec.halfHeight
                    shape_id = builder.add_shape_cylinder(
                        **shape_params,
                        radius=radius,
                        half_height=half_height,
                    )
                elif key == UsdPhysics.ObjectType.ConeShape:
                    # Apply axis rotation to transform
                    axis = int(shape_spec.axis)
                    shape_params["xform"] = wp.transform(
                        shape_params["xform"].p, shape_params["xform"].q * quat_between_axes(Axis.Z, axis)
                    )
                    radius = shape_spec.radius
                    half_height = shape_spec.halfHeight
                    shape_id = builder.add_shape_cone(
                        **shape_params,
                        radius=radius,
                        half_height=half_height,
                    )
                elif key == UsdPhysics.ObjectType.MeshShape:
                    # Resolve mesh hull vertex limit from schema with fallback to parameter
                    # The mesh needs its render material when anything will draw it: either
                    # the collider itself is visible, or it is viewport geometry whose
                    # authored topology is about to be split off as a visual shape.
                    maxhullvert = collider_properties.maxhullvert
                    if collider_is_visible or splits_off_visual_copy:
                        # Drawn colliders should render with the same visual material metadata
                        # as visual-only mesh imports.
                        mesh = visuals.get_mesh_with_visual_material(prim, path_name=path, maxhullvert=maxhullvert)
                    else:
                        # Not viewport-drawn, but the viewer still draws these under show_collision /
                        # show_static, so the mesh still carries the resolved material.
                        mesh = visuals.get_mesh_with_material(prim, maxhullvert=maxhullvert)
                    # add_shape_mesh() rejects SDF cfg fields on meshes; strip them and
                    # write the SDF intent to the builder lists, deferring the build to finalize().
                    mesh_shape_params = dict(shape_params)
                    mesh_shape_params["cfg"] = replace(
                        shape_params["cfg"],
                        sdf_max_resolution=None,
                        sdf_target_voxel_size=None,
                        sdf_narrow_band_range=(-0.1, 0.1),
                        sdf_texture_format="uint16",
                        sdf_padding=None,
                        is_hydroelastic=False,
                    )
                    shape_id = builder.add_shape_mesh(
                        scale=wp.vec3(*shape_spec.meshScale),
                        mesh=mesh,
                        **mesh_shape_params,
                    )
                    builder.shape_sdf_max_resolution[shape_id] = sdf_max_resolution
                    builder.shape_sdf_target_voxel_size[shape_id] = sdf_target_voxel_size
                    builder.shape_sdf_narrow_band_range[shape_id] = sdf_narrow_band_range
                    builder.shape_sdf_texture_format[shape_id] = sdf_texture_format
                    builder.shape_sdf_padding[shape_id] = sdf_padding
                    # kh is a material param; persist regardless of hydro state.
                    builder.shape_material_kh[shape_id] = kh
                    if is_hydroelastic:
                        builder.shape_flags[shape_id] |= ShapeFlags.HYDROELASTIC
                    if collider_is_enabled and not skip_mesh_approximation:
                        approximation = collider_properties.approximation
                        if approximation is not None:
                            if has_sdf_api and approximation.lower() != "none":
                                # physics:approximation belongs to PhysicsMeshCollisionAPI;
                                # it has no meaning on a NewtonSDFCollisionAPI prim.
                                warnings.warn(
                                    f"{prim.GetPath()}: physics:approximation={approximation!r} is "
                                    f"ignored on a shape with NewtonSDFCollisionAPI applied.",
                                    NewtonWarning,
                                    stacklevel=3,
                                )
                            else:
                                remeshing_method = approximation_to_remeshing_method.get(approximation.lower(), None)
                                if remeshing_method is None:
                                    if verbose:
                                        logger.warning(
                                            "Unknown physics:approximation attribute '%s' on shape at '%s'.",
                                            approximation,
                                            path,
                                        )
                                else:
                                    remeshing_kwargs = ()
                                    if remeshing_method == "coacd" and usd.has_applied_api_schema(
                                        prim, "PhysxConvexDecompositionCollisionAPI"
                                    ):
                                        remeshing_kwargs = _physx_convex_decomposition_kwargs(prim, R)
                                    remeshing_queue.setdefault((remeshing_method, remeshing_kwargs), []).append(
                                        shape_id
                                    )
                                    if splits_off_visual_copy:
                                        approximated_viewport_shapes.add(shape_id)

                elif key == UsdPhysics.ObjectType.PlaneShape:
                    # Warp uses +Z convention for planes
                    if shape_spec.axis != UsdPhysics.Axis.Z:
                        xform = shape_params["xform"]
                        axis_q = quat_between_axes(Axis.Z, usd_axis_to_axis[shape_spec.axis])
                        shape_params["xform"] = wp.transform(xform.p, xform.q * axis_q)
                    shape_id = builder.add_shape_plane(
                        **shape_params,
                        width=0.0,
                        length=0.0,
                    )
                else:
                    raise NotImplementedError(f"Shape type {key} not supported yet")

                path_shape_map[path] = shape_id
                path_shape_scale[path] = scale
                imported_rigid_collider_groups[path] = collision_groups

                # Restore the real collision margin when shell thickness was substituted.
                # TODO: Consider adding a dedicated shell_thickness field to ShapeConfig
                # so inertia thickness and collision margin don't share the same slot.
                if shell_thickness_val is not None and math.isfinite(float(shell_thickness_val)) and shape_id >= 0:
                    builder.shape_margin[shape_id] = margin_val

                if collider_is_enabled and body_id >= 0:
                    # Only an authored center needs signed world scale. A collider on the body
                    # prim shares the body's MassAPI, which is applied once to the aggregate.
                    mass_api = None if path == body_path else _read_mass_api(prim)
                    prim_scale = (1.0, 1.0, 1.0)
                    if (
                        mass_api is not None
                        and mass_api.center_of_mass is not None
                        and all(map(math.isfinite, mass_api.center_of_mass))
                    ):
                        if body_rotations is None:
                            paths, descs = ret_dict[UsdPhysics.ObjectType.RigidBody]
                            body_rotations = {str(p): d.rotation for p, d in zip(paths, descs, strict=False)}
                        prim_scale = _collider_prim_scale(
                            xform_cache.GetLocalToWorldTransform(prim),
                            body_rotations.get(body_path),
                            shape_spec.localRot,
                        )
                    if not has_shape_material:
                        missing_material_prims.append(prim)
                        missing_material_indices.append(len(collider_masses))
                    # Captured before mesh approximation replaces the shape source.
                    collider_mass = MassInputCollider.from_shape(
                        builder,
                        shape_id,
                        label=path,
                        density=material.density if has_shape_material else default_shape_density,
                        thickness=inertia_margin,
                        mass_api=mass_api,
                        prim_xform=local_xform if mass_api is not None else None,
                        prim_scale=prim_scale,
                        mesh_inertia=collider_properties.mesh_inertia,
                        mesh_inertia_maxhullvert=collider_properties.mesh_inertia_maxhullvert,
                    )
                    if (
                        collider_properties.mesh_inertia == "convex"
                        and collider_properties.mesh_inertia_maxhullvert > 0
                    ):
                        # A limited hull depends on vertex order, which normal and UV splitting change.
                        collider_mass = replace(collider_mass, src=visuals.get_mesh_cached(prim))
                    collider_masses.append(collider_mass)

                _collect_filtered_pairs(prim, authored_filtered_path_pairs)

    # Match ComputeMassProperties for density while leaving contact properties as parsed.
    # UsdShade resolves ancestor and collection bindings and their relative strengths.
    if missing_material_prims:
        materials, _ = UsdShade.MaterialBindingAPI.ComputeBoundMaterials(missing_material_prims, "physics")
        for index, bound in zip(missing_material_indices, materials, strict=True):
            if bound and bound.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
                density = _get_physics_material(str(bound.GetPath())).density
                if density != default_shape_density:
                    collider_masses[index] = replace(collider_masses[index], density=density)

    # All visual and collider meshes are known. Share each atlas before approximation copies visual meshes.
    visuals.resolve_udim_textures(builder)

    # Approximate meshes. ``physics:approximation`` belongs to
    # UsdPhysicsMeshCollisionAPI and is scoped to collision: it says which shape to
    # collide against, not which to draw. Approximating a prim that is viewport
    # geometry therefore splits it in two -- an approximated collider and a visual
    # carrying the authored topology -- rather than replacing what is drawn.
    #
    # Viewport geometry is decided by USD purpose and visibility alone. A prim whose
    # purpose resolves to ``default`` is drawable whether that value was authored or
    # inherited from the fallback, and whether or not a material is bound; the
    # collider display policy that governs pure colliders does not apply to a prim
    # that is also render geometry. ``approximate_meshes`` copies shapes carrying
    # VISIBLE, so mark these before handing them over.
    for (remeshing_method, remeshing_kwargs), shape_ids in remeshing_queue.items():
        drawn = [s for s in shape_ids if s in approximated_viewport_shapes] if load_visual_shapes else []
        for shape_id in drawn:
            builder.shape_flags[shape_id] |= int(ShapeFlags.VISIBLE)
        if drawn:
            builder.approximate_meshes(
                method=remeshing_method, shape_indices=drawn, keep_visual_shapes=True, **dict(remeshing_kwargs)
            )
        # Colliders that are not render geometry keep no visual: there is nothing
        # authored to preserve. If one is on screen it is because the collider
        # display policy put it there, and what it should show is the collider.
        drawn_set = set(drawn)
        rest = [s for s in shape_ids if s not in drawn_set]
        if rest:
            builder.approximate_meshes(
                method=remeshing_method, shape_indices=rest, keep_visual_shapes=False, **dict(remeshing_kwargs)
            )


def _physx_convex_decomposition_kwargs(prim: Usd.Prim, resolver: SchemaResolverManager) -> tuple[tuple[str, Any], ...]:
    """Apply the PhysX hull-count limit independently to each mesh component."""
    max_hulls = resolver.get_value(prim, prim_type=PrimType.SHAPE, key="convex_decomposition_max_hulls")
    if max_hulls is None:
        return ()
    # CoACD enforces the hull-count limit only when merging is enabled.
    return (("max_convex_hull", max_hulls), ("merge", True))


def _gf_quat_matrix(quat) -> np.ndarray:
    """Return the rotation matrix of a ``Gf`` quaternion."""
    return _quat_matrix((*quat.GetImaginary(), quat.GetReal()))


def _collider_prim_scale(collider_world, body_rotation, local_rotation) -> tuple[float, float, float]:
    """Return the signed scale of a collider prim frame relative to its unscaled body frame.

    The body frame of an imported body is unscaled, so the collider prim frame carries the
    body's scale as well as its own. The signs match ``local_rotation``, so reflections of
    the collider or inherited from the body keep an authored center of mass in place.
    """
    # Gf matrices transform row vectors; transpose to the column-vector convention.
    linear = np.array(collider_world, dtype=np.float64)[:3, :3].T
    if body_rotation is not None:
        linear = _gf_quat_matrix(body_rotation).T @ linear
    relative = _gf_quat_matrix(local_rotation).T @ linear
    return tuple(float(v) for v in np.diag(relative))
