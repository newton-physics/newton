# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import logging
import math
import os
import tempfile
import threading
import warnings
import weakref
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from functools import wraps
from itertools import pairwise
from typing import Any

import numpy as np
import warp as wp

import newton

from ..core.types import override
from ..exceptions import NewtonWarning
from ..utils.mesh import compute_vertex_normals

try:
    from pxr import Gf, Sdf, Usd, UsdGeom, Vt
except ImportError:
    Gf = Sdf = Usd = UsdGeom = Vt = None

from .utils import promote_to_clamped_float_array
from .viewer import _DEFAULT_LAYER_ID, ViewerBase

logger = logging.getLogger(__name__)


def _recording_write(method):
    """Serialize writes with ownership transfer of this viewer's recording."""

    @wraps(method)
    def write(self, *args, **kwargs):
        with self._write_lock:
            if self._recording_state != "recording":
                raise RuntimeError(f"This USD viewer's recording is {self._recording_state}")
            return method(self, *args, **kwargs)

    return write


# transforms a cylinder such that it connects the two points pos0, pos1
def _compute_segment_xform(pos0, pos1):
    mid = (pos0 + pos1) * 0.5
    height = (pos1 - pos0).GetLength()

    dir = (pos1 - pos0) / height

    rot = Gf.Rotation()
    rot.SetRotateInto((0.0, 0.0, 1.0), Gf.Vec3d(dir))

    scale = Gf.Vec3f(1.0, 1.0, height)

    return (mid, Gf.Quath(rot.GetQuat()), scale)


def _usd_add_xform(prim):
    prim = UsdGeom.Xform(prim)
    prim.ClearXformOpOrder()

    prim.AddTranslateOp()
    prim.AddOrientOp()
    prim.AddScaleOp()


def _usd_set_xform(
    xform,
    pos: tuple | None = None,
    rot: tuple | None = None,
    scale: tuple | None = None,
    time: float = 0.0,
):
    xform = UsdGeom.Xform(xform)

    xform_ops = xform.GetOrderedXformOps()

    if pos is not None:
        xform_ops[0].Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])), time)
    if rot is not None:
        xform_ops[1].Set(Gf.Quatf(float(rot[3]), float(rot[0]), float(rot[1]), float(rot[2])), time)
    if scale is not None:
        xform_ops[2].Set(Gf.Vec3d(float(scale[0]), float(scale[1]), float(scale[2])), time)


class ViewerUSD(ViewerBase):
    """
    USD viewer backend for Newton physics simulations.

    This backend creates a USD stage and manages mesh prototypes and instanced rendering
    using PointInstancers. It supports time-sampled transforms for efficient playback
    and visualization of simulation data.
    """

    _root_path = "/root"
    _export_gprims = True
    _supports_deformable_visual_meshes = True
    _recording_owners: weakref.WeakValueDictionary[Sdf.Layer, ViewerUSD] = weakref.WeakValueDictionary()
    _recording_lock = threading.RLock()

    @dataclass
    class _ExportComposition:
        """Authored root-layer dependencies shared by export finalization."""

        target_specs: list[Sdf.AttributeSpec | Sdf.RelationshipSpec]
        arcs: dict[Sdf.Path, tuple[Sdf.Reference | Sdf.Payload, Sdf.Path | None]]
        """Arc sites with their authored arcs and resolved root-layer targets, if any."""

    def __init__(
        self,
        output_path: str,
        fps: int = 60,
        up_axis: str = "Z",
        num_frames: int | None = 100,
        scaling: float = 1.0,
        points_as_spheres: bool = True,
    ):
        """
        Initialize the USD viewer backend for Newton physics simulations.

        Args:
            output_path: Path to the output USD file.
            fps: Frames per second for time sampling. Default is 60.
            up_axis: USD up axis, either 'Y' or 'Z'. Default is 'Z'.
            num_frames: Maximum number of frames to record. Default is 100. If None, recording is unlimited.
            scaling: Uniform scaling applied to the scene root. Default is 1.0.
            points_as_spheres: When True, :meth:`log_points` renders points as a
                :class:`~pxr.UsdGeom.PointInstancer` of :class:`~pxr.UsdGeom.Sphere`
                prototypes scaled by ``radii``, instead of flat
                :class:`~pxr.UsdGeom.Points` splats. Default is True.

        Raises:
            ImportError: If the usd-core package is not installed.
        """
        if Usd is None:
            raise ImportError("usd-core package is required for ViewerUSD. Install with: pip install usd-core")

        self._write_lock = threading.RLock()
        self._recording_state = "recording"
        super().__init__()

        self.output_path = os.path.abspath(output_path)
        self.fps = fps
        self.up_axis = up_axis
        self.scaling = scaling
        self.num_frames = num_frames
        self.points_as_spheres = points_as_spheres

        # Create USD stage. If this output path is already registered in the
        # current process, reuse and clear the existing layer instead of
        # calling CreateNew() again (which raises for duplicate identifiers).
        # Resolve symlinks so aliases cannot acquire separate recording owners
        # that would later save to the same file.
        recording_path = os.path.realpath(self.output_path)
        with self._recording_lock:
            existing_layer = Sdf.Layer.Find(recording_path)
            if existing_layer is not None:
                previous_owner = self._recording_owners.get(existing_layer)
                with previous_owner._write_lock if previous_owner is not None else nullcontext():
                    existing_layer.Clear()
                    if previous_owner is not None:
                        previous_owner._recording_state = "superseded"
                        del self._recording_owners[existing_layer]
                    self.stage = Usd.Stage.Open(existing_layer)
            else:
                self.stage = Usd.Stage.CreateNew(recording_path)
            self._recording_owners[self.stage.GetRootLayer()] = self
            self.stage.SetTimeCodesPerSecond(fps)  # number of timeCodes per second for data storage
            self.stage.SetFramesPerSecond(fps)  # display frame rate (timeline FPS in DCC tools)
            self.stage.SetStartTimeCode(0)

            axis_token = {
                "X": UsdGeom.Tokens.x,
                "Y": UsdGeom.Tokens.y,
                "Z": UsdGeom.Tokens.z,
            }.get(self.up_axis.strip().upper())

            UsdGeom.SetStageUpAxis(self.stage, axis_token)
            UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)

            self.root = UsdGeom.Xform.Define(self.stage, self._root_path)

            # apply root scaling
            self.root.ClearXformOpOrder()
            s = self.root.AddScaleOp()
            s.Set(Gf.Vec3d(float(scaling), float(scaling), float(scaling)), 0.0)

            self.stage.SetDefaultPrim(self.root.GetPrim())

        # Track current frame
        self._frame_index = 0
        self._frame_count = 0

        self.set_model(None)

    @override
    def _init_extra_layer_state(self, layer) -> None:
        super()._init_extra_layer_state(layer)
        layer._meshes = {}  # mesh_name -> prototype path
        layer._instance_groups = {}  # instance_name -> group prim for individually referenced meshes
        layer._instancers = {}  # instancer_name -> UsdGeom.PointInstancer
        layer._points = {}  # point_name -> UsdGeom.Points
        layer._preview_materials: dict[tuple, Any] = {}  # material key -> UsdShade.Material
        layer._texture_paths: dict[str, tuple[Any, str, str]] = {}  # mesh -> (texture object, digest, file)
        layer._mesh_appearance: dict[str, dict[str, Any]] = {}
        layer._instance_appearance: dict[str, dict[str, Any]] = {}

    def _reset_stage(self):
        self.stage.GetRootLayer().Clear()
        self.stage.SetTimeCodesPerSecond(self.fps)
        self.stage.SetFramesPerSecond(self.fps)
        self.stage.SetStartTimeCode(0)
        axis_token = {
            "X": UsdGeom.Tokens.x,
            "Y": UsdGeom.Tokens.y,
            "Z": UsdGeom.Tokens.z,
        }.get(self.up_axis.strip().upper())
        UsdGeom.SetStageUpAxis(self.stage, axis_token)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        self.root = UsdGeom.Xform.Define(self.stage, self._root_path)
        self.root.ClearXformOpOrder()
        s = self.root.AddScaleOp()
        s.Set(Gf.Vec3d(float(self.scaling), float(self.scaling), float(self.scaling)), 0.0)
        self.stage.SetDefaultPrim(self.root.GetPrim())
        self._frame_index = 0
        self._frame_count = 0

    @staticmethod
    def _save_texture_atomic(tex_array: np.ndarray, tex_path: str) -> None:
        """Write a texture image atomically so readers never see a partial PNG."""
        from PIL import Image

        tex_dir = os.path.dirname(tex_path)
        base_name = os.path.basename(tex_path)
        tmp_path = None
        try:
            fd, tmp_path = tempfile.mkstemp(prefix=f".{base_name}.", suffix=".tmp", dir=tex_dir)
            os.close(fd)
            Image.fromarray(tex_array).save(tmp_path, format="PNG")
            os.replace(tmp_path, tex_path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def _remove_active_layer_prims(self):
        names = set(self._meshes) | set(self._instance_groups) | set(self._instancers) | set(self._points)
        for name in sorted(names, key=lambda item: self._get_path(item).count("/"), reverse=True):
            if self._is_layer_owned_path(name):
                self.stage.RemovePrim(self._get_path(name))

        material_paths = {material.GetPath() for material in self._preview_materials.values()}
        for material_path in sorted(material_paths, key=lambda path: str(path).count("/"), reverse=True):
            self.stage.RemovePrim(material_path)

    def _has_user_layers(self) -> bool:
        return any(layer_id != _DEFAULT_LAYER_ID for layer_id in self._layers)

    def clear_model(self):
        with self._write_lock:
            if self._recording_state == "recording" and hasattr(self, "stage") and self.stage is not None:
                if self._active_layer_id == _DEFAULT_LAYER_ID and not self._has_user_layers():
                    self._reset_stage()
                else:
                    self._remove_active_layer_prims()

            super().clear_model()

    @override
    @_recording_write
    def set_model(self, model: newton.Model | None):
        """Set the model for the current recording.

        Args:
            model: The Newton model to visualize.
        """
        super().set_model(model)

    @override
    @_recording_write
    def log_state(self, state: newton.State):
        """Log simulation state to the current recording.

        Args:
            state: The current state of the simulation.
        """
        super().log_state(state)

    @override
    @_recording_write
    def begin_frame(self, time: float):
        """
        Begin a new frame at the given simulation time.

        Args:
            time: The simulation time for the new frame.
        """
        super().begin_frame(time)
        # Floor with a tolerance so accumulated float time just below a frame boundary maps to that frame.
        self._frame_index = math.floor(time * self.fps + 1.0e-4)
        self._frame_count += 1

        # Update stage end time if needed
        if self._frame_index > self.stage.GetEndTimeCode():
            self.stage.SetEndTimeCode(self._frame_index)

    @override
    def end_frame(self):
        """
        End the current frame.

        This method is a placeholder for any end-of-frame logic required by the backend.
        """
        pass

    @override
    def is_running(self):
        """
        Check if the viewer is still running.

        Returns:
            bool: False if the frame limit is exceeded, True otherwise.
        """
        if self._recording_state != "recording" or self.stage is None:
            return False
        if self.num_frames is not None:
            return self._frame_count < self.num_frames
        return True

    @staticmethod
    def _matches_saved_layer(layer: Sdf.Layer, saved: Sdf.Layer) -> bool:
        """Compare authored paths and values without converting large arrays to text."""
        paths = []
        saved_paths = []
        layer.Traverse(Sdf.Path.absoluteRootPath, paths.append)
        saved.Traverse(Sdf.Path.absoluteRootPath, saved_paths.append)
        # Connection and relationship target specs have no fields of their own
        # in the Sdf schema. Their authored paths are in their parent list ops.
        paths = [path for path in paths if not path.IsTargetPath()]
        saved_paths = [path for path in saved_paths if not path.IsTargetPath()]
        # ListInfoKeys excludes child names, which are covered by traversal.
        if set(paths) != set(saved_paths):
            return False
        for path in paths:
            spec = layer.GetObjectAtPath(path)
            saved_spec = saved.GetObjectAtPath(path)
            if spec is None or saved_spec is None:
                return False
            keys = set(spec.ListInfoKeys())
            if keys != set(saved_spec.ListInfoKeys()):
                return False
            try:
                if any(spec.GetInfo(key) != saved_spec.GetInfo(key) for key in keys):
                    return False
            except (TypeError, ValueError):
                return False
        return True

    def _get_export_composition(self) -> _ExportComposition | None:
        """Collect root-layer dependencies if the composition is safe to optimize.

        Only local layer opinions and independent, single-hop references and
        payloads are supported. More complex composition can hide geometry
        dependencies or weaker authored defaults elsewhere in the stage.
        """
        from pxr import Ar, Tf

        stage = self.stage
        if stage.GetCompositionErrors():
            return None
        root = stage.GetRootLayer()
        session = stage.GetSessionLayer()
        layers = set(stage.GetUsedLayers())
        context = stage.GetPathResolverContext()
        if context != Ar.GetResolver().CreateDefaultContextForAsset(root.realPath):
            return None
        composition = self._ExportComposition([], {})
        asset_layers = {}
        arc_sites = {layer: set() for layer in layers}
        arc_targets = set()
        unsupported_fields = {
            "clips",
            "clipSets",
            "relocates",
            Sdf.PrimSpec.InheritPathsKey,
            Sdf.PrimSpec.SpecializesKey,
            Sdf.PrimSpec.VariantSelectionKey,
            Sdf.PrimSpec.VariantSetNamesKey,
        }
        arc_keys = (Sdf.PrimSpec.ReferencesKey, Sdf.PrimSpec.PayloadKey)
        path_expression_types = (Sdf.ValueTypeNames.PathExpression, Sdf.ValueTypeNames.PathExpressionArray)
        connection_key = Sdf.AttributeSpec.ConnectionPathsKey
        target_key = Sdf.RelationshipSpec.TargetsKey
        check_array_edits = Usd.GetVersion() >= (0, 26, 3)

        def resolve_layer(anchor, asset_path):
            if not asset_path:
                return anchor
            key = (anchor, asset_path)
            if key not in asset_layers:
                asset_layers[key] = Sdf.Layer.FindRelativeToLayer(anchor, asset_path)
            return asset_layers[key]

        with Ar.ResolverContextBinder(context):
            for layer in layers:
                if layer.HasRelocates():
                    return None
                # A filesystem alias may be a separate cached Sdf layer that
                # will see different data when the root is saved and reopened.
                if layer != root and layer != session:
                    if layer.dirty or not layer.realPath or not root.realPath:
                        return None
                    try:
                        if os.path.samefile(layer.realPath, root.realPath):
                            return None
                        # A clean cached layer can still differ from the file
                        # that a new process will load after export.
                        if (
                            layer.GetFileFormat().formatId not in ("usd", "usda", "usdc")
                            or layer.GetFileFormatArguments()
                            or layer.GetExternalAssetDependencies()
                        ):
                            return None
                        saved_layer = Sdf.Layer.OpenAsAnonymous(layer.realPath)
                        if not saved_layer or not self._matches_saved_layer(layer, saved_layer):
                            return None
                    except (OSError, Tf.ErrorException):
                        return None
                # Inactive or unresolved assets may conceal opinions that are
                # not represented in the live stage's used-layer set.
                if any(resolve_layer(layer, asset) not in layers for asset in layer.subLayerPaths):
                    return None

                paths = []
                layer.Traverse(Sdf.Path.absoluteRootPath, paths.append)
                for path in paths:
                    if path.ContainsPrimVariantSelection():
                        return None
                    if path.IsPropertyPath():
                        prop = layer.GetPropertyAtPath(path)
                        if isinstance(prop, Sdf.AttributeSpec):
                            if prop.typeName in path_expression_types:
                                return None
                            default = prop.default if prop.HasInfo("default") else None
                            # Animation blocks hide samples but still allow
                            # weaker defaults to resolve.
                            if isinstance(default, Sdf.AnimationBlock):
                                return None
                            # Array edits compose with weaker values, so even
                            # compacting samples on a separate weaker spec can
                            # change their animation.
                            if (
                                check_array_edits
                                and prop.typeName.isArray
                                and (
                                    hasattr(default, "ComposeOver")
                                    or any(
                                        hasattr(layer.QueryTimeSample(path, time), "ComposeOver")
                                        for time in layer.ListTimeSamplesForPath(path)
                                    )
                                )
                            ):
                                return None
                            if layer == root and prop.HasInfo(connection_key):
                                composition.target_specs.append(prop)
                        elif layer == root and isinstance(prop, Sdf.RelationshipSpec) and prop.HasInfo(target_key):
                            composition.target_specs.append(prop)
                        continue
                    if not path.IsPrimPath():
                        continue
                    spec = layer.GetPrimAtPath(path)
                    fields = spec.ListInfoKeys()
                    if unsupported_fields.intersection(fields):
                        return None
                    arcs = []
                    for key in arc_keys:
                        if key in fields:
                            arc_list = spec.GetInfo(key)
                            if arc_list.deletedItems or arc_list.orderedItems:
                                return None
                            arcs.extend(arc_list.GetAddedOrExplicitItems())
                    if not arcs:
                        continue
                    if len(arcs) != 1:
                        return None
                    arc = arcs[0]
                    target_layer = resolve_layer(layer, arc.assetPath)
                    if target_layer not in layers:
                        return None
                    if target_layer == root:
                        if layer != root:
                            return None
                    target = arc.primPath or target_layer.GetDefaultPrimAsPath()
                    if not target.IsPrimPath():
                        return None
                    if (target_layer, target) not in arc_targets and target_layer.GetPrimAtPath(target) is None:
                        return None
                    arc_sites[layer].add(path)
                    arc_targets.add((target_layer, target))
                    if layer == root:
                        composition.arcs[path] = (arc, target if target_layer == root else None)

        # Sublayers can contribute additional arcs or weaker defaults at a
        # referenced prim. Allow purely local layer stacks as before.
        if arc_targets and any(layer.subLayerPaths for layer in layers):
            return None
        arc_ancestors = {
            layer: {
                ancestor for parent in {path.GetParentPath() for path in sites} for ancestor in parent.GetPrefixes()
            }
            for layer, sites in arc_sites.items()
        }
        # A single-hop arc graph has no nested authoring sites or targets
        # overlapping other arc sites. Otherwise introducing a default in
        # one branch can mask a weaker authored default in another branch.
        if any(sites & arc_ancestors[layer] for layer, sites in arc_sites.items()):
            return None
        if any(
            target in arc_ancestors[layer] or any(prefix in arc_sites[layer] for prefix in target.GetPrefixes())
            for layer, target in arc_targets
        ):
            return None
        return composition

    def _collapse_constant_time_samples(self, composition: _ExportComposition):
        """Replace constant time samples with default values in the export layer."""
        layer = self.stage.GetRootLayer()
        paths = []
        layer.Traverse(Sdf.Path.absoluteRootPath, paths.append)

        # Decide from the original composed defaults before authoring any new
        # defaults that could affect other attributes through references.
        candidates = {}
        animated_overrides = []
        for path in paths:
            spec = layer.GetAttributeAtPath(path)
            if spec is None:
                continue

            times = layer.ListTimeSamplesForPath(path)
            if (times or spec.HasInfo("spline")) and not spec.HasInfo("default"):
                animated_overrides.append(path)
            if not times:
                continue

            # Erasing samples can reactivate a spline retained on the same spec.
            if spec.HasInfo("spline"):
                continue

            value = layer.QueryTimeSample(path, times[0])
            if isinstance(value, (Sdf.ValueBlock, Sdf.AnimationBlock)):
                continue

            if any(layer.QueryTimeSample(path, time) != value for time in times[1:]):
                continue

            # Preserve a distinct value requested at the default time code.
            if spec.HasInfo("default") and spec.default != value:
                continue

            attr = self.stage.GetAttributeAtPath(path)
            if not attr:
                continue
            info = attr.GetResolveInfo(Usd.TimeCode.Default())
            if info.ValueIsBlocked() or (info.GetSource() == Usd.ResolveInfoSourceDefault and attr.Get() != value):
                continue

            if len(times) > 1 and spec.typeName.scalarType in (
                Sdf.ValueTypeNames.Quath,
                Sdf.ValueTypeNames.Quatf,
                Sdf.ValueTypeNames.Quatd,
            ):
                # Identical non-unit quaternions can interpolate nonlinearly,
                # with the largest deviation at the midpoint. Use USD's own
                # interpolation, including for quaternion arrays.
                start, end = max(pairwise(times), key=lambda interval: interval[1] - interval[0])
                midpoint = 0.5 * start + 0.5 * end
                if self.stage.GetInterpolationType() != Usd.InterpolationTypeLinear or attr.Get(midpoint) != value:
                    continue

            candidates[path] = (spec, times, value)

        # A source default also resolves at dependent sites that retain their
        # own animation. Protect such defaults unless the site is itself
        # being compacted or its resolved default would stay the same.
        # Export composition permits only independent, single-hop arcs.
        for path in animated_overrides:
            if path in candidates:
                continue
            for prefix in path.GetPrimPath().GetPrefixes():
                if prefix not in composition.arcs:
                    continue
                _, target = composition.arcs[prefix]
                if target is not None:
                    source_path = path.ReplacePrefix(prefix, target)
                    candidate = candidates.get(source_path)
                    if candidate is not None:
                        attr = self.stage.GetAttributeAtPath(path)
                        if not attr or attr.Get() != candidate[2]:
                            del candidates[source_path]
                break

        with Sdf.ChangeBlock():
            for spec, times, value in candidates.values():
                spec.default = value
                for time in times:
                    layer.EraseTimeSample(spec.path, time)

    @staticmethod
    def _is_instance_root_property(name: str) -> bool:
        """Identify properties that remain editable on an instance root."""
        return name in (
            "visibility",
            "purpose",
            "xformOpOrder",
            "primvars:displayColor",
            "primvars:displayOpacity",
        ) or name.startswith(("xformOp:", "material:binding", "primvars:displayColor:", "primvars:displayOpacity:"))

    def _finalize_instances(self, composition: _ExportComposition) -> None:
        """Enable native instancing for simple, unmodified references at export time.

        Keep the recording hierarchy when a source or instance has separately
        authored geometry, descendants, or composition dependencies that would
        be affected by moving the geometry under an instance root.
        """
        from ..usd.utils import get_applied_api_schemas  # noqa: PLC0415

        stage = self.stage
        layer = stage.GetRootLayer()
        if layer.subLayerPaths:
            return

        sources = {prim.GetPath() for state in self._layers.values() for prim in state._meshes.values() if prim}
        groups = {prim.GetPath() for state in self._layers.values() for prim in state._instance_groups.values() if prim}
        references = defaultdict(list)
        unsafe_targets = set()
        geometry_targets = set()

        for path, (arc, target) in composition.arcs.items():
            if target is None:
                continue
            if isinstance(arc, Sdf.Reference) and not arc.assetPath and arc.primPath and path.GetParentPath() in groups:
                references[target].append(path)
            else:
                unsafe_targets.add(target)

        # Inspect authored relationship and connection list edits, including
        # edits beneath inactive or instance roots.
        connection_key = Sdf.AttributeSpec.ConnectionPathsKey
        target_key = Sdf.RelationshipSpec.TargetsKey
        for prop in composition.target_specs:
            path = prop.path
            is_relationship = isinstance(prop, Sdf.RelationshipSpec)
            target_list = prop.GetInfo(target_key if is_relationship else connection_key)
            # Every authored list edit can depend on the original target path.
            target_paths = (
                target_list.explicitItems
                if target_list.isExplicit
                else (*target_list.GetAddedOrExplicitItems(), *target_list.deletedItems, *target_list.orderedItems)
            )
            targets = [target.MakeAbsolutePath(path.GetPrimPath()) for target in target_paths]
            geometry_targets.update(
                target.GetPrimPath()
                for target in targets
                if target.IsPropertyPath() and not self._is_instance_root_property(target.name)
            )
            owner = stage.GetPrimAtPath(path.GetPrimPath()) if is_relationship and prop.name == "prototypes" else None
            if not (owner and owner.IsA(UsdGeom.PointInstancer)):
                geometry_targets.update(target for target in targets if target.IsPrimPath())

        composition_paths = set(composition.arcs) | references.keys() | unsafe_targets
        model_properties = {"extentsHint", "proxyPrim", *UsdGeom.ModelAPI.GetSchemaAttributeNames()}
        for source in sorted(sources):
            instances = references.get(source)
            if not instances:
                continue
            roots = {source, *instances}
            if roots & unsafe_targets:
                continue
            if any(
                ancestor in composition_paths for path in (source, *instances) for ancestor in path.GetPrefixes()[:-1]
            ):
                continue
            prim = stage.GetPrimAtPath(source)
            spec = layer.GetPrimAtPath(source)
            if not prim or spec is None or source in composition.arcs:
                continue
            instance_prims = [stage.GetPrimAtPath(path) for path in instances]
            if not prim.IsActive() or any(not instance or not instance.IsActive() for instance in instance_prims):
                continue
            children = prim.GetAllChildren()
            wrapped = (
                prim.IsA(UsdGeom.Xform)
                and len(children) == 1
                and children[0].GetName() == "geom"
                and children[0].IsA(UsdGeom.Gprim)
                and not children[0].GetAllChildren()
            )
            if not wrapped and (children or not prim.IsA(UsdGeom.Gprim)):
                continue
            # Model and hierarchy properties can be meaningful without an
            # applied schema token. Keep their owning prims intact.
            if any(
                obj.HasAuthoredMetadata("kind")
                or obj.HasAuthoredMetadata("assetInfo")
                or any(
                    name in model_properties or name.startswith(("model:", "constraintTargets:", "collection:"))
                    for name in obj.GetAuthoredPropertyNames()
                )
                or any(api != "MaterialBindingAPI" for api in get_applied_api_schemas(obj))
                for obj in (prim, *children, *instance_prims)
            ):
                continue
            # Local descendant or geometry opinions would be hidden by native
            # instancing or become invalid if the source geometry moved.
            if any(
                item.nameChildren
                or item.typeName
                or any(not self._is_instance_root_property(prop.name) for prop in item.properties)
                for item in (layer.GetPrimAtPath(path) for path in instances)
            ):
                continue

            if not wrapped:
                if roots & geometry_targets:
                    continue
                # Only constant display values can inherit from an Xform.
                # Connections on these primvars do not inherit onto geometry.
                if any(
                    pv
                    and (
                        pv.GetAttr().HasAuthoredConnections()
                        or pv.GetIndicesAttr().HasAuthoredConnections()
                        or (pv.HasAuthoredValue() and pv.GetInterpolation() != UsdGeom.Tokens.constant)
                    )
                    for path in roots
                    for name in ("displayColor", "displayOpacity")
                    for pv in (UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(path)).GetPrimvar(name),)
                ):
                    continue
                child_path = source.AppendChild("geom")
                if stage.GetPrimAtPath(child_path):
                    continue
                properties = [prop for prop in spec.properties if not self._is_instance_root_property(prop.name)]

            # Update each source and its instances in one round of USD change processing.
            with Sdf.ChangeBlock():
                if not wrapped:
                    child = Sdf.CreatePrimInLayer(layer, child_path)
                    child.specifier = Sdf.SpecifierDef
                    child.typeName = spec.typeName
                    # Move properties without remapping their targets to the new geometry child.
                    edit = Sdf.BatchNamespaceEdit()
                    for prop in properties:
                        edit.Add(prop.path, child_path.AppendProperty(prop.name))
                    if not layer.Apply(edit):
                        # The property move is atomic; remove the unused child on failure.
                        cleanup = Sdf.BatchNamespaceEdit()
                        cleanup.Add(Sdf.NamespaceEdit.Remove(child_path))
                        layer.Apply(cleanup)
                        raise RuntimeError(f"Failed to move USD geometry properties from '{source}'")
                    spec.typeName = "Xform"
                # Author in the saved layer regardless of the stage's current edit target.
                for path in instances:
                    layer.GetPrimAtPath(path).instanceable = True

    @override
    def close(self):
        """
        Finalize and save the USD stage.

        This should be called when all logging is complete to ensure the USD file is written.
        """
        with self._recording_lock, self._write_lock:
            if self.stage is None:
                return
            layer = self.stage.GetRootLayer()
            # Reopening an output path transfers ownership of the shared layer.
            # A superseded viewer must not finalize or save its successor.
            if self._recording_owners.get(layer) is not self:
                self.stage = None
                return

            if self._recording_state != "finalized":
                self._recording_state = "finalizing"
                # The saved root layer will be reopened without these stage-specific
                # composition settings, which can hide authored defaults or dependencies.
                if (
                    layer.permissionToEdit
                    and self.stage.GetSessionLayer().empty
                    and not self.stage.GetMutedLayers()
                    and self.stage.GetLoadRules() == Usd.StageLoadRules.LoadAll()
                    and self.stage.GetPopulationMask() == Usd.StagePopulationMask.All()
                ):
                    composition = self._get_export_composition()
                    if composition is not None:
                        self._finalize_instances(composition)
                        self._collapse_constant_time_samples(composition)
                self._recording_state = "finalized"
            # Retain the finalized layer for a save retry if writing fails.
            if not layer.Save():
                raise RuntimeError(f"Failed to save USD recording '{layer.identifier}'")
            del self._recording_owners[layer]
            self.stage = None

        if self.output_path:
            logger.info("USD output saved in: %s", os.path.abspath(self.output_path))

    def _get_path(self, name):
        # Handle both absolute and relative paths correctly
        if name.startswith("/"):
            return self._root_path + name
        else:
            return f"{self._root_path}/{name}"

    @override
    @_recording_write
    def _log_deformable_visual_mesh(self, name, points, indices, *, hidden=False, **kwargs):
        name = self._qualify(name)
        existing = self._meshes.get(name)
        if hidden and existing is not None:
            existing.GetVisibilityAttr().Set("invisible", self._frame_index)
            return
        self.log_mesh(name, points, indices, hidden=hidden, **kwargs)

    @override
    @_recording_write
    def log_mesh(
        self,
        name: str,
        points: wp.array[wp.vec3],
        indices: wp.array[wp.int32] | wp.array[wp.uint32],
        normals: wp.array[wp.vec3] | None = None,
        uvs: wp.array[wp.vec2] | None = None,
        texture: np.ndarray | str | None = None,
        hidden: bool = False,
        backface_culling: bool = True,
        color: tuple[float, float, float] | None = None,
        roughness: float | None = None,
        metallic: float | None = None,
        dynamic: bool = False,
        opacity: float | None = None,
    ):
        """
        Create a USD mesh prototype from vertex and index data.

        The output is a polygonal mesh with explicit per-vertex normals.
        Missing normals are generated by averaging adjacent triangle normals,
        matching the smooth default of the OpenGL viewer. Source subdivision
        control surfaces are not reconstructed from the triangles.

        Texture arrays are cached by object identity; a new array with the same
        pixels reuses the exported file after decoding and hashing it. Reuse the
        same array for unchanged frames to avoid that work. Pass a new array or
        path to replace an image; in-place edits are not detected. A call that omits ``texture`` or
        ``uvs`` removes a texture bound by an earlier call, as in ViewerGL, while
        omitted colors and material values persist. Material bindings are not
        time-sampled, so a replacement applies to the whole export.

        Args:
            name: Mesh name or Sdf.Path string.
            points: Vertex positions as a warp array of wp.vec3.
            indices: Triangle indices as a warp array of wp.uint32.
            normals: Vertex normals as a warp array of wp.vec3.
            uvs: UV coordinates as a warp array of wp.vec2.
            texture: Optional texture path/URL or image array.
            hidden: If True, mesh will be hidden.
            backface_culling: If True, enable backface culling.
            color: Optional base color as an RGB tuple with values in
                [0, 1]. Used when no texture is provided.
            roughness: Surface roughness in ``[0, 1]``. ``0`` is perfectly
                smooth, ``1`` is fully rough.
            metallic: Metallicity in ``[0, 1]``. ``0`` is dielectric, ``1``
                is metal.
            dynamic: Whether mesh topology may change between frames.
            opacity: Optional display opacity in [0, 1].
        """

        name = self._qualify(name)
        self._remove_retyped_prototype(name, UsdGeom.Mesh)

        # Convert warp arrays to numpy
        points_np = points.numpy().astype(np.float32)
        indices_np = indices.numpy().astype(np.uint32)
        face_vertex_counts = [3] * (len(indices_np) // 3)

        if name not in self._meshes:
            self._ensure_scopes_for_path(self.stage, self._get_path(name))

            mesh_prim = UsdGeom.Mesh.Define(self.stage, self._get_path(name))

            # Store the prototype path
            self._meshes[name] = mesh_prim

        mesh_prim = self._meshes[name]
        mesh_prim.GetDoubleSidedAttr().Set(not backface_culling)
        topology_time = self._frame_index if dynamic else Usd.TimeCode.Default()
        mesh_prim.GetFaceVertexCountsAttr().Set(face_vertex_counts, topology_time)
        mesh_prim.GetFaceVertexIndicesAttr().Set(indices_np, topology_time)
        # These are final triangles, not subdivision control cages. USD only
        # honors the supplied shading normals on polygonal meshes.
        mesh_prim.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
        mesh_prim.GetPointsAttr().Set(points_np, self._frame_index)
        mesh_prim.GetExtentAttr().Set(UsdGeom.Mesh.ComputeExtent(points_np), self._frame_index)

        valid_texture = texture is not None and uvs is not None
        previous_texture = self._mesh_appearance.get(name, {}).get("texture")
        appearance = self._mesh_appearance.setdefault(name, {})
        for key, value in (("color", color), ("roughness", roughness), ("metallic", metallic), ("opacity", opacity)):
            if value is not None:
                appearance[key] = value
        appearance["texture"] = texture if valid_texture else None
        appearance["texture_path"] = self._resolve_texture_path(name, texture) if valid_texture else None
        color, roughness, metallic, opacity = (
            appearance.get(key) for key in ("color", "roughness", "metallic", "opacity")
        )

        normals_np = (
            normals.numpy().astype(np.float32) if normals is not None else compute_vertex_normals(points_np, indices_np)
        )
        mesh_prim.GetNormalsAttr().Set(normals_np, self._frame_index)
        mesh_prim.SetNormalsInterpolation(UsdGeom.Tokens.vertex)

        # Set UVs if provided
        if uvs is not None:
            uvs_np = uvs.numpy().astype(np.float32) if isinstance(uvs, wp.array) else np.asarray(uvs, dtype=np.float32)
            pv_api = UsdGeom.PrimvarsAPI(mesh_prim)
            st_pv = pv_api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
            st_pv.Set(uvs_np)

        # A UsdUVTexture shader without an "st" primvar would sample undefined data.
        if valid_texture:
            material = self._get_preview_surface_material(
                name,
                texture=appearance["texture_path"],
                opacity=opacity,
                roughness=roughness,
                metallic=metallic,
            )
        elif (
            color is not None
            or roughness is not None
            or metallic is not None
            or opacity is not None
            or previous_texture is not None
        ):
            material = self._get_preview_surface_material(
                name,
                color=color,
                opacity=opacity,
                roughness=roughness,
                metallic=metallic,
            )
        else:
            material = None

        if material is not None:
            self._bind_material(mesh_prim.GetPrim(), material)
            material_path = str(material.GetPath())
            if material_path != appearance.get("material_path"):
                appearance["material_path"] = material_path
                self._refresh_mesh_instance_materials(name)

        # how to hide the prototype mesh but not the instances in USD?
        mesh_prim.GetVisibilityAttr().Set("inherited" if not hidden else "invisible", self._frame_index)

        if opacity is not None:
            primvars = UsdGeom.PrimvarsAPI(mesh_prim)
            display_opacity = primvars.GetPrimvar("displayOpacity")
            if not display_opacity:
                display_opacity = primvars.CreatePrimvar(
                    "displayOpacity", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.constant, 1
                )
            display_opacity.Set([float(np.clip(opacity, 0.0, 1.0))], self._frame_index)

    @override
    @_recording_write
    def log_geo(
        self,
        name: str,
        geo_type: int,
        geo_scale: tuple[float, ...],
        geo_thickness: float,
        geo_is_solid: bool,
        geo_src: newton.Mesh | newton.Heightfield | None = None,
        hidden: bool = False,
    ):
        """
        Log a geometry prototype, as a native USD Gprim where one exists.

        Spheres, capsules, cylinders, cones, boxes, and ellipsoids become
        ``UsdGeom`` Gprims; other types are tessellated via :meth:`log_mesh`.

        Args:
            name: Unique path/name used to register the geometry.
            geo_type: Geometry type value from :class:`newton.GeoType`.
            geo_scale: Geometry scale tuple, interpreted per geometry type.
            geo_thickness: Shell thickness for non-solid mesh generation.
            geo_is_solid: Whether to render mesh geometry as a solid.
            geo_src: Source mesh or heightfield for mesh-based ``geo_type`` values.
            hidden: Whether the geometry should be hidden.
        """
        if self._export_gprims and self._log_gprim(self._qualify(name), int(geo_type), geo_scale, hidden):
            return
        super().log_geo(name, geo_type, geo_scale, geo_thickness, geo_is_solid, geo_src=geo_src, hidden=hidden)

    def _log_gprim(self, name: str, geo_type: int, geo_scale: tuple[float, ...], hidden: bool) -> bool:
        """Define a Gprim prototype; return False if ``geo_type`` needs a mesh."""
        schema = {
            newton.GeoType.SPHERE: UsdGeom.Sphere,
            newton.GeoType.CAPSULE: UsdGeom.Capsule,
            newton.GeoType.CYLINDER: UsdGeom.Cylinder,
            newton.GeoType.CONE: UsdGeom.Cone,
            newton.GeoType.BOX: UsdGeom.Cube,
            newton.GeoType.ELLIPSOID: UsdGeom.Sphere,
        }.get(geo_type)
        scale = [float(v) for v in geo_scale]
        if schema is None or (geo_type == newton.GeoType.CYLINDER and len(scale) > 2 and scale[2] != 0.0):
            return False
        if geo_type == newton.GeoType.ELLIPSOID and not scale:
            scale = [1.0]

        is_scaled = geo_type in (newton.GeoType.BOX, newton.GeoType.ELLIPSOID)
        if is_scaled:
            self._remove_retyped_prototype(name, UsdGeom.Xform, child_type=schema)
        else:
            self._remove_retyped_prototype(name, schema)
        path = self._get_path(name)
        self._ensure_scopes_for_path(self.stage, path)
        # Time-sample the size so re-logging a prototype animates it, like mesh points.
        time = self._frame_index
        if is_scaled:
            # Instances override the prototype's xformOps, so scale a child
            # Gprim whose schema fallbacks give it unit half-extents.
            root = UsdGeom.Xform.Define(self.stage, path)
            gprim = schema.Define(self.stage, f"{path}/geom")
            UsdGeom.XformCommonAPI(gprim).SetScale(Gf.Vec3f(*(scale + scale[:1] * 2)[:3]), time)
        else:
            # Schema fallback axis is Z, matching Newton's shape convention.
            root = gprim = schema.Define(self.stage, path)
            gprim.GetRadiusAttr().Set(scale[0], time)
            if geo_type != newton.GeoType.SPHERE:
                gprim.GetHeightAttr().Set(2.0 * scale[1], time)

        gprim.GetExtentAttr().Set(UsdGeom.Boundable.ComputeExtentFromPlugins(gprim, time), time)
        root.GetVisibilityAttr().Set("invisible" if hidden else "inherited", time)
        self._meshes[name] = root
        return True

    def _remove_retyped_prototype(self, name: str, prim_type: type, child_type: type | None = None) -> None:
        # A prim's type cannot vary over time, and redefining it in place would
        # keep a stale /geom child or hand log_mesh a non-mesh prim.
        existing = self._meshes.get(name)
        if existing is None:
            return
        prim = existing.GetPrim()
        child = prim.GetChild("geom")
        if prim.IsA(prim_type) and (child_type is None or child.IsA(child_type)):
            return
        old_type = f"{prim.GetTypeName()}/{child.GetTypeName()}" if child else prim.GetTypeName()
        new_type = f"{prim_type.__name__}/{child_type.__name__}" if child_type else prim_type.__name__
        warnings.warn(
            f"ViewerUSD: prototype '{name}' changed from {old_type} to {new_type}; "
            "replacing it discards its earlier time samples.",
            NewtonWarning,
            stacklevel=3,
        )
        self.stage.RemovePrim(existing.GetPath())
        del self._meshes[name]
        # A Gprim replacement bypasses log_mesh, which would otherwise reset this.
        self._mesh_appearance.pop(name, None)

    def _resolve_texture_path(self, mesh_name: str, texture) -> str | None:
        """Resolve a texture path or export an image array next to the USD file."""
        if isinstance(texture, str):
            return os.path.abspath(texture)

        cached = self._texture_paths.get(mesh_name)
        if cached is not None and cached[0] is texture:
            return cached[2]

        from ..utils.texture import load_texture  # noqa: PLC0415

        tex_array = load_texture(texture)
        if tex_array is None:
            return None

        tex_dir = os.path.dirname(self.output_path)
        safe_name = mesh_name.replace("/", "_").replace("\\", "_")
        # Renderers cache images by path. Do not overwrite an earlier texture
        # when its replacement needs to be loaded by an already-open scene.
        digest = hashlib.blake2s(str(tex_array.shape).encode() + tex_array.tobytes(), digest_size=8).hexdigest()
        tex_path = os.path.join(tex_dir, f"_tex_{safe_name}_{digest}.png")
        if (cached is None or cached[1] != digest) and not os.path.exists(tex_path):
            try:
                self._save_texture_atomic(tex_array, tex_path)
            except Exception as exc:
                warnings.warn(
                    f"ViewerUSD: failed to export texture for mesh '{mesh_name}': {exc}. "
                    "Mesh will render without texture.",
                    NewtonWarning,
                    stacklevel=2,
                )
                return None

        # A new array object with the same pixels keeps its export.
        self._texture_paths[mesh_name] = (texture, digest, tex_path)
        return tex_path

    @staticmethod
    def _material_float(value: float | None, default: float) -> float:
        if value is None:
            return float(default)
        return float(np.clip(value, 0.0, 1.0))

    @staticmethod
    def _material_color(color: tuple[float, float, float] | np.ndarray | None) -> tuple[float, float, float]:
        if color is None:
            return (0.5, 0.5, 0.5)
        color_np = np.asarray(color, dtype=np.float32).reshape(3)
        return tuple(float(v) for v in np.clip(color_np, 0.0, 1.0))

    @staticmethod
    def _material_key_value(value: float) -> float:
        return round(float(value), 6)

    def _preview_surface_opacity_value(self, requested_opacity: float) -> float:
        return requested_opacity

    def _preview_surface_ior_value(self, requested_opacity: float) -> float | None:
        return None

    def _get_preview_surface_material(
        self,
        mesh_name: str,
        *,
        texture=None,
        color: tuple[float, float, float] | np.ndarray | None = None,
        opacity: float | None = None,
        roughness: float | None = None,
        metallic: float | None = None,
        emissive_color: tuple[float, float, float] | np.ndarray | None = None,
    ):
        """Return a cached UsdPreviewSurface material for the requested appearance."""
        from pxr import Sdf as _Sdf
        from pxr import UsdShade

        tex_path = self._resolve_texture_path(mesh_name, texture) if texture is not None else None
        color_value = self._material_color(color)
        requested_opacity_value = self._material_float(opacity, 1.0)
        opacity_value = self._preview_surface_opacity_value(requested_opacity_value)
        roughness_value = self._material_float(roughness, 0.5)
        metallic_value = self._material_float(metallic, 0.0)
        emissive_value = self._material_color(emissive_color) if emissive_color is not None else None
        ior_value = self._preview_surface_ior_value(requested_opacity_value)

        key = (
            "preview",
            os.path.normcase(tex_path) if tex_path is not None else None,
            tuple(self._material_key_value(v) for v in color_value),
            self._material_key_value(opacity_value),
            self._material_key_value(roughness_value),
            self._material_key_value(metallic_value),
            tuple(self._material_key_value(v) for v in emissive_value) if emissive_value is not None else None,
            self._material_key_value(ior_value) if ior_value is not None else None,
        )
        if key in self._preview_materials:
            return self._preview_materials[key]

        digest = hashlib.blake2s(repr(key).encode("utf-8"), digest_size=8).hexdigest()
        mat_path = self._texture_material_path(f"{mesh_name}_{digest}")
        self._ensure_scopes_for_path(self.stage, mat_path)

        material = UsdShade.Material.Define(self.stage, mat_path)
        surface = UsdShade.Shader.Define(self.stage, f"{mat_path}/PreviewSurface")
        surface.CreateIdAttr("UsdPreviewSurface")
        diff_input = surface.CreateInput("diffuseColor", _Sdf.ValueTypeNames.Color3f)
        surface.CreateInput("roughness", _Sdf.ValueTypeNames.Float).Set(roughness_value)
        surface.CreateInput("metallic", _Sdf.ValueTypeNames.Float).Set(metallic_value)
        surface.CreateInput("opacity", _Sdf.ValueTypeNames.Float).Set(opacity_value)
        surface.CreateInput("opacityMode", _Sdf.ValueTypeNames.Token).Set("transparent")
        surface.CreateInput("opacityThreshold", _Sdf.ValueTypeNames.Float).Set(0.0)
        if emissive_value is not None:
            surface.CreateInput("emissiveColor", _Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive_value))
        if ior_value is not None:
            surface.CreateInput("ior", _Sdf.ValueTypeNames.Float).Set(ior_value)
        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")

        if tex_path is not None:
            tex_reader = UsdShade.Shader.Define(self.stage, f"{mat_path}/DiffuseTexture")
            tex_reader.CreateIdAttr("UsdUVTexture")
            tex_reader.CreateInput("file", _Sdf.ValueTypeNames.Asset).Set(tex_path)
            tex_reader.CreateInput("sourceColorSpace", _Sdf.ValueTypeNames.Token).Set("auto")
            tex_reader.CreateInput("wrapS", _Sdf.ValueTypeNames.Token).Set("repeat")
            tex_reader.CreateInput("wrapT", _Sdf.ValueTypeNames.Token).Set("repeat")
            tex_reader.CreateOutput("rgb", _Sdf.ValueTypeNames.Float3)
            diff_input.ConnectToSource(tex_reader.ConnectableAPI(), "rgb")

            st_reader = UsdShade.Shader.Define(self.stage, f"{mat_path}/PrimvarSt")
            st_reader.CreateIdAttr("UsdPrimvarReader_float2")
            st_reader.CreateInput("varname", _Sdf.ValueTypeNames.Token).Set("st")
            st_reader.CreateOutput("result", _Sdf.ValueTypeNames.Float2)
            tex_reader.CreateInput("st", _Sdf.ValueTypeNames.Float2).ConnectToSource(
                st_reader.ConnectableAPI(), "result"
            )
        else:
            diff_input.Set(Gf.Vec3f(*color_value))

        self._preview_materials[key] = material
        return material

    @staticmethod
    def _bind_material(prim, material):
        from pxr import UsdShade

        UsdShade.MaterialBindingAPI.Apply(prim)
        UsdShade.MaterialBindingAPI(prim).Bind(material)

    def _texture_material_path(self, mesh_name: str) -> str:
        safe = mesh_name.replace("/", "_").lstrip("_")
        return f"{self._root_path}/Materials/mat_{safe}"

    @override
    @_recording_write
    def notify_model_changed(self, flags: newton.ModelFlags | int) -> None:
        if flags & newton.ModelFlags.SHAPE_TYPE_AND_SOURCE and self._shape_geometry_changed():
            raise NotImplementedError(
                "ViewerUSD does not support shape geometry changes such as body variant selection."
            )
        super().notify_model_changed(flags)

    # log a set of instances as individual mesh prims, slower but makes it easier
    # to do post-editing of instance materials etc. default for Newton shapes
    @override
    @_recording_write
    def log_instances(
        self,
        name: str,
        mesh: str,
        xforms: wp.array[wp.transform] | None,
        scales: wp.array[wp.vec3] | None,
        colors: wp.array[wp.vec3] | None,
        materials: wp.array[wp.vec4] | None,
        hidden: bool = False,
        opacities: wp.array[wp.float32] | None = None,
    ):
        """
        Log a batch of mesh instances for rendering.

        Args:
            name: Unique name for the instancer.
            mesh: Name of the base mesh.
            xforms: Array of transforms.
            scales: Array of scales.
            colors: Array of colors.
            materials: Array of materials.
            hidden: Whether the instances are hidden.
            opacities: Array of opacity values.
        """
        name = self._qualify(name)
        mesh = self._qualify(mesh)

        # Get prototype path
        if mesh not in self._meshes:
            msg = f"Mesh prototype '{mesh}' not found for log_instances(). Call log_mesh() first."
            raise RuntimeError(msg)

        self._ensure_scopes_for_path(self.stage, self._get_path(name) + "/scope")
        group_prim = self.stage.GetPrimAtPath(self._get_path(name))
        if group_prim:
            self._instance_groups[name] = group_prim
            UsdGeom.Imageable(group_prim).GetVisibilityAttr().Set(
                "inherited" if not hidden else "invisible", self._frame_index
            )

        if xforms is not None:
            xforms = xforms.numpy()
        else:
            xforms = np.empty((0, 7), dtype=np.float32)

        if scales is not None:
            scales = scales.numpy()
        else:
            scales = np.ones((len(xforms), 3), dtype=np.float32)

        if colors is not None:
            colors = colors.numpy()
        if materials is not None:
            materials = materials.numpy()
        if opacities is not None:
            opacities = promote_to_clamped_float_array(opacities, len(xforms), value_name="Opacity")

        appearance_changed = colors is not None or materials is not None or opacities is not None
        appearance = self._instance_appearance.setdefault(name, {})
        appearance["mesh"] = mesh
        appearance["count"] = len(xforms)
        if colors is not None:
            appearance["colors"] = np.asarray(colors, dtype=np.float32)
        if materials is not None:
            appearance["materials"] = np.asarray(materials, dtype=np.float32)
        if opacities is not None:
            appearance["opacities"] = np.asarray(opacities, dtype=np.float32)

        cached_colors = appearance.get("colors")
        cached_materials = appearance.get("materials")
        cached_opacities = appearance.get("opacities")
        if cached_colors is not None and len(cached_colors) != len(xforms):
            appearance.pop("colors", None)
            cached_colors = None
        if cached_materials is not None and len(cached_materials) != len(xforms):
            appearance.pop("materials", None)
            cached_materials = None
        if cached_opacities is not None and len(cached_opacities) != len(xforms):
            appearance.pop("opacities", None)
            cached_opacities = None

        mesh_appearance = self._mesh_appearance.get(mesh, {})
        mesh_texture = mesh_appearance.get("texture_path")
        mesh_opacity = mesh_appearance.get("opacity")

        for i in range(len(xforms)):
            instance_path = self._get_path(name) + f"/instance_{i}"
            instance = self.stage.GetPrimAtPath(instance_path)
            created_instance = False

            if not instance:
                instance = self.stage.DefinePrim(instance_path)
                instance.GetReferences().AddInternalReference(self._get_path(mesh))
                created_instance = True

                _usd_add_xform(instance)

            UsdGeom.Imageable(instance).GetVisibilityAttr().Set(
                "inherited" if not hidden else "invisible", self._frame_index
            )

            # update transform
            if xforms is not None:
                pos = xforms[i][:3]
                rot = xforms[i][3:7]

                _usd_set_xform(instance, pos, rot, scales[i], self._frame_index)

            # update color
            if colors is not None:
                primvars = UsdGeom.PrimvarsAPI(instance)
                displayColor = primvars.GetPrimvar("displayColor")
                if not displayColor:
                    displayColor = primvars.CreatePrimvar(
                        "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.constant, 1
                    )
                displayColor.Set(colors[i], self._frame_index)
            if opacities is not None:
                primvars = UsdGeom.PrimvarsAPI(instance)
                displayOpacity = primvars.GetPrimvar("displayOpacity")
                if not displayOpacity:
                    displayOpacity = primvars.CreatePrimvar(
                        "displayOpacity", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.constant, 1
                    )
                displayOpacity.Set([float(opacities[i])], self._frame_index)

            material_color = cached_colors[i] if cached_colors is not None else mesh_appearance.get("color")
            material_params = cached_materials[i] if cached_materials is not None else None
            material_opacity = cached_opacities[i] if cached_opacities is not None else mesh_opacity
            if (appearance_changed or created_instance) and (
                material_color is not None or material_opacity is not None or material_params is not None
            ):
                use_texture = mesh_texture is not None and (
                    material_params is None or len(material_params) < 4 or material_params[3] > 0.5
                )
                roughness = (
                    float(material_params[0]) if material_params is not None and len(material_params) > 0 else None
                )
                metallic = (
                    float(material_params[1]) if material_params is not None and len(material_params) > 1 else None
                )
                material = self._get_preview_surface_material(
                    mesh,
                    texture=mesh_texture if use_texture else None,
                    color=None if use_texture else material_color,
                    opacity=float(material_opacity) if material_opacity is not None else None,
                    roughness=roughness,
                    metallic=metallic,
                )
                self._bind_material(instance, material)

    def _refresh_mesh_instance_materials(self, mesh: str) -> list[tuple[str, int, str]]:
        """Refresh local instance overrides after the prototype material changes."""
        updated = []
        base = self._mesh_appearance[mesh]
        mesh_path = Sdf.Path(self._get_path(mesh))
        for name, appearance in self._instance_appearance.items():
            if appearance.get("mesh") != mesh:
                continue
            for i in range(appearance["count"]):
                instance = self.stage.GetPrimAtPath(self._get_path(name) + f"/instance_{i}")
                if not instance or not instance.GetRelationship("material:binding").HasAuthoredTargets():
                    continue
                # Reusing a USD group name can leave instances on its previous prototype.
                references = instance.GetMetadata("references")
                if not references or not any(ref.primPath == mesh_path for ref in references.GetAppliedItems()):
                    continue
                # A binding inherited through the prototype needs no local override.
                binding_path = instance.GetPath().AppendProperty("material:binding")
                if not self.stage.GetRootLayer().GetRelationshipAtPath(binding_path):
                    updated.append((name, i, base["material_path"]))
                    continue
                colors = appearance.get("colors")
                params = appearance.get("materials")
                opacities = appearance.get("opacities")
                color = colors[i] if colors is not None else base.get("color")
                material_params = params[i] if params is not None else None
                use_texture = base.get("texture_path") is not None and (
                    material_params is None or material_params[3] > 0.5
                )
                material = self._get_preview_surface_material(
                    mesh,
                    texture=base.get("texture_path") if use_texture else None,
                    color=None if use_texture else color,
                    roughness=float(material_params[0]) if material_params is not None else None,
                    metallic=float(material_params[1]) if material_params is not None else None,
                    opacity=float(opacities[i]) if opacities is not None else base.get("opacity"),
                )
                self._bind_material(instance, material)
                updated.append((name, i, str(material.GetPath())))
        return updated

    # log a set of instances as a point instancer, faster but less flexible
    @_recording_write
    def log_instances_point_instancer(
        self,
        name: str,
        mesh: str,
        xforms: wp.array[wp.transform] | None,
        scales: wp.array[wp.vec3] | np.ndarray | None,
        colors: (
            wp.array[wp.vec3] | wp.array[wp.float32] | tuple[float, float, float] | list[float] | np.ndarray | None
        ),
        materials: wp.array[wp.vec4] | None,
        *,
        opacities: wp.array[wp.float32] | None = None,
    ):
        """
        Create or update a PointInstancer for mesh instances.

        Args:
            name: Instancer name or Sdf.Path string.
            mesh: Mesh prototype name (must be previously logged).
            xforms: Instance transforms as a warp array of wp.transform.
            scales: Instance scales as a warp array of wp.vec3.
            colors: Instance colors as a warp array of wp.vec3.
            materials: Instance materials as a warp array of wp.vec4.
            opacities: Instance opacities as a warp array of wp.float32.

        Raises:
            RuntimeError: If the mesh prototype is not found.
        """
        name = self._qualify(name)
        mesh = self._qualify(mesh)

        # Get prototype path
        if mesh not in self._meshes:
            msg = f"Mesh prototype '{mesh}' not found for log_instances(). Call log_mesh() first."
            raise RuntimeError(msg)

        num_instances = len(xforms)

        # Create instancer if it doesn't exist
        if name not in self._instancers:
            self._ensure_scopes_for_path(self.stage, self._get_path(name))

            instancer = UsdGeom.PointInstancer.Define(self.stage, self._get_path(name))
            instancer.CreateIdsAttr().Set(list(range(num_instances)))
            instancer.CreateProtoIndicesAttr().Set([0] * num_instances)
            UsdGeom.PrimvarsAPI(instancer).CreatePrimvar(
                "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex, 1
            )
            UsdGeom.PrimvarsAPI(instancer).CreatePrimvar(
                "displayOpacity", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex, 1
            )

            # Set the prototype relationship
            instancer.GetPrototypesRel().AddTarget(self._get_path(mesh))

            self._instancers[name] = instancer

        instancer = self._instancers[name]

        # Convert transforms to USD format
        if xforms is not None:
            xforms_np = xforms.numpy()

            # Extract positions from warp transforms using vectorized operations
            # Warp transform format: [x, y, z, qx, qy, qz, qw]
            positions = xforms_np[:, :3].astype(np.float32)

            # Convert quaternion format: Warp (x, y, z, w) → USD (w, (x,y,z))
            # USD expects quaternions as Gf.Quath(real, imag_vec3)
            quat_w = xforms_np[:, 6].astype(np.float32)
            quat_xyz = xforms_np[:, 3:6].astype(np.float32)

            # Create orientations list with proper USD quaternion format
            orientations = []
            for i in range(num_instances):
                quat = Gf.Quath(
                    float(quat_w[i]), Gf.Vec3h(float(quat_xyz[i, 0]), float(quat_xyz[i, 1]), float(quat_xyz[i, 2]))
                )
                orientations.append(quat)

            # Handle scales with numpy operations
            if scales is None:
                scales = np.ones((num_instances, 3), dtype=np.float32)
            elif isinstance(scales, wp.array):
                scales = scales.numpy().astype(np.float32)

            # Set attributes at current time
            instancer.GetPositionsAttr().Set(positions, self._frame_index)
            instancer.GetOrientationsAttr().Set(orientations, self._frame_index)

            if scales is not None:
                instancer.GetScalesAttr().Set(scales, self._frame_index)

            if colors is not None:
                # Promote colors to proper numpy array format
                colors_np = self._promote_colors_to_array(colors, num_instances)

                # Set color per-instance
                displayColor = UsdGeom.PrimvarsAPI(instancer).GetPrimvar("displayColor")
                displayColor.Set(colors_np, self._frame_index)

                # Explicit identity indices [0, 1, 2, ...], otherwise OV won't pick them up
                indices = Vt.IntArray(range(num_instances))
                displayColor.SetIndices(indices, self._frame_index)

            if opacities is not None:
                opacities_np = promote_to_clamped_float_array(opacities, num_instances, value_name="Opacity")
                displayOpacity = UsdGeom.PrimvarsAPI(instancer).GetPrimvar("displayOpacity")
                displayOpacity.Set(opacities_np, self._frame_index)
                indices = Vt.IntArray(range(num_instances))
                displayOpacity.SetIndices(indices, self._frame_index)
        instancer.GetVisibilityAttr().Set("inherited", self._frame_index)

    # Abstract methods that need basic implementations
    @override
    @_recording_write
    def log_lines(
        self,
        name: str,
        starts: wp.array[wp.vec3] | None,
        ends: wp.array[wp.vec3] | None,
        colors: (wp.array[wp.vec3] | wp.array[wp.float32] | tuple[float, float, float] | list[float] | None),
        width: float = 0.01,
        hidden: bool = False,
    ):
        """Debug helper to add a line list as a set of capsules

        Args:
            name: Unique name for the line batch.
            starts: The vertices of the lines (wp.array)
            ends: The vertices of the lines (wp.array)
            colors: The colors of the lines (wp.array)
            width: The width of the lines.
            hidden: Whether the lines are hidden.
        """

        name = self._qualify(name)

        if name not in self._instancers:
            self._ensure_scopes_for_path(self.stage, self._get_path(name))

            instancer = UsdGeom.PointInstancer.Define(self.stage, self._get_path(name))

            # define nested capsule prim
            instancer_capsule = UsdGeom.Capsule.Define(self.stage, instancer.GetPath().AppendChild("capsule"))
            instancer_capsule.GetRadiusAttr().Set(width)

            instancer.CreatePrototypesRel().SetTargets([instancer_capsule.GetPath()])
            UsdGeom.PrimvarsAPI(instancer).CreatePrimvar(
                "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex, 1
            )

            self._instancers[name] = instancer

        instancer = self._instancers[name]

        if starts is not None and ends is not None:
            num_lines = int(len(starts))
            if num_lines > 0:
                # bring to host
                starts = starts.numpy()
                ends = ends.numpy()

                line_positions = []
                line_rotations = []
                line_scales = []

                for i in range(num_lines):
                    pos0 = starts[i]
                    pos1 = ends[i]

                    (pos, rot, scale) = _compute_segment_xform(
                        Gf.Vec3f(float(pos0[0]), float(pos0[1]), float(pos0[2])),
                        Gf.Vec3f(float(pos1[0]), float(pos1[1]), float(pos1[2])),
                    )

                    line_positions.append(pos)
                    line_rotations.append(rot)
                    line_scales.append(scale)

                instancer.GetPositionsAttr().Set(line_positions, self._frame_index)
                instancer.GetOrientationsAttr().Set(line_rotations, self._frame_index)
                instancer.GetScalesAttr().Set(line_scales, self._frame_index)
                instancer.GetProtoIndicesAttr().Set([0] * num_lines, self._frame_index)
                instancer.CreateIdsAttr().Set(list(range(num_lines)))

                if colors is not None:
                    # Promote colors to proper numpy array format
                    colors_np = self._promote_colors_to_array(colors, num_lines)

                    # Set color per-instance
                    displayColor = UsdGeom.PrimvarsAPI(instancer).GetPrimvar("displayColor")
                    displayColor.Set(colors_np, self._frame_index)

                    # Explicit identity indices [0, 1, 2, ...], otherwise OV won't pick them up
                    indices = Vt.IntArray(range(num_lines))
                    displayColor.SetIndices(indices, self._frame_index)

        instancer.GetVisibilityAttr().Set("inherited" if not hidden else "invisible", self._frame_index)

    @override
    @_recording_write
    def log_points(
        self,
        name: str,
        points: wp.array[wp.vec3] | None,
        radii: wp.array[wp.float32] | float | None = None,
        colors: (wp.array[wp.vec3] | wp.array[wp.float32] | tuple[float, float, float] | list[float] | None) = None,
        hidden: bool = False,
    ):
        """Log points as a USD primitive.

        By default, each point is an instance of a ``UsdGeom.Sphere`` prototype
        under a ``UsdGeom.PointInstancer``. Set ``points_as_spheres=False`` to
        write flat ``UsdGeom.Points`` splats instead.

        Args:
            name: Unique name for the point primitive.
            points: Point positions.
            radii: Point radii or a single shared radius.
            colors: Optional per-point colors or a shared RGB triplet.
            hidden: Whether the point primitive is hidden.

        Returns:
            ``Sdf.Path`` of the created/updated primitive.
        """
        name = self._qualify(name)

        if points is None:
            path = self._get_path(name)
            if self.points_as_spheres:
                instancer = UsdGeom.PointInstancer.Get(self.stage, path)
            else:
                instancer = UsdGeom.Points.Get(self.stage, path)
            if instancer:
                instancer.GetVisibilityAttr().Set("invisible", self._frame_index)
                return instancer.GetPath()
            return

        num_points = len(points)

        if radii is None:
            radii = 0.1

        if np.isscalar(radii):
            radius_interp = "constant"
        else:
            radius_interp = "vertex"

        colors, color_interp = self._normalize_point_colors(colors, num_points)

        path = self._get_path(name)

        if self.points_as_spheres:
            if name not in self._instancers:
                self._ensure_scopes_for_path(self.stage, path)
                instancer = UsdGeom.PointInstancer.Define(self.stage, path)
                sphere = UsdGeom.Sphere.Define(self.stage, instancer.GetPath().AppendChild("sphere"))
                sphere.GetRadiusAttr().Set(1.0)
                instancer.CreatePrototypesRel().SetTargets((sphere.GetPath(),))
                if colors is not None:
                    UsdGeom.PrimvarsAPI(instancer).CreatePrimvar(
                        "displayColor", Sdf.ValueTypeNames.Color3fArray, color_interp, 1
                    )
                self._instancers[name] = instancer

            instancer = self._instancers[name]

            # Proto indices must be updated every frame: particle count can vary due to stream compaction.
            instancer.GetProtoIndicesAttr().Set(Vt.IntArray([0] * num_points), self._frame_index)
            instancer.GetPositionsAttr().Set(points.numpy(), self._frame_index)

            # PointInstancer scales are vec3; broadcast scalar or per-point radius to (N, 3).
            if np.isscalar(radii):
                scales = np.full((num_points, 3), radii, dtype=np.float32)
            else:
                r = radii.numpy() if isinstance(radii, wp.array) else np.array(radii, dtype=np.float32)
                scales = np.stack([r, r, r], axis=1)
            instancer.GetScalesAttr().Set(scales, self._frame_index)

            if colors is not None:
                primvar = UsdGeom.PrimvarsAPI(instancer).GetPrimvar("displayColor")
                if not primvar:
                    primvar = UsdGeom.PrimvarsAPI(instancer).CreatePrimvar(
                        "displayColor", Sdf.ValueTypeNames.Color3fArray, color_interp, 1
                    )
                primvar.Set(colors, self._frame_index)

            instancer.GetVisibilityAttr().Set("inherited" if not hidden else "invisible", self._frame_index)
            return instancer.GetPath()

        instancer = UsdGeom.Points.Get(self.stage, path)
        if not instancer:
            self._ensure_scopes_for_path(self.stage, path)
            instancer = UsdGeom.Points.Define(self.stage, path)
            self._points[name] = instancer

            UsdGeom.Primvar(instancer.GetWidthsAttr()).SetInterpolation(radius_interp)
            UsdGeom.Primvar(instancer.GetDisplayColorAttr()).SetInterpolation(color_interp)
        else:
            self._points[name] = instancer

        instancer.GetPointsAttr().Set(points.numpy(), self._frame_index)

        # convert radii to widths for USD
        if np.isscalar(radii):
            widths = (radii * 2.0,)
        elif isinstance(radii, wp.array):
            widths = radii.numpy() * 2.0
        else:
            widths = np.array(radii) * 2.0

        instancer.GetWidthsAttr().Set(widths, self._frame_index)

        if colors is not None:
            instancer.GetDisplayColorAttr().Set(colors, self._frame_index)

        instancer.GetVisibilityAttr().Set("inherited" if not hidden else "invisible", self._frame_index)
        return instancer.GetPath()

    @override
    def log_array(self, name: str, array: wp.array[Any] | np.ndarray):
        """
        Log array data (not implemented for USD backend).

        This method is a placeholder and does not log array data in the USD backend.

        Args:
            name: Unique path/name for the array signal.
            array: Array data to visualize.
        """
        pass

    @override
    def log_scalar(self, name: str, value: int | float | bool | np.number, *, clear: bool = False, smoothing: int = 1):
        """
        Log scalar value (not implemented for USD backend).

        This method is a placeholder and does not log scalar values in the USD backend.

        Args:
            name: Unique path/name for the scalar signal.
            value: Scalar value to visualize.
            clear: Ignored by this backend.
            smoothing: Ignored by this backend.
        """
        pass

    @override
    def apply_forces(self, state: newton.State):
        """USD backend does not apply interactive forces.

        Args:
            state: Current simulation state.
        """
        pass

    def _promote_colors_to_array(self, colors, num_items):
        """
        Helper method to promote colors to a numpy array format.

        Parameters:
            colors: Input colors in various formats (wp.array, list/tuple, np.ndarray)
            num_items: Number of items that need colors

        Returns:
            np.ndarray: Colors as numpy array with shape (num_items, 3)
        """
        if colors is None:
            return None

        if isinstance(colors, wp.array):
            # Convert warp array to numpy
            return colors.numpy()
        elif isinstance(colors, list | tuple) and len(colors) == 3 and all(np.isscalar(x) for x in colors):
            # Single color (list/tuple of 3 floats) - promote to array with one value per item
            return np.tile(colors, (num_items, 1))
        elif isinstance(colors, np.ndarray):
            # Already numpy array - pass through
            return colors
        else:
            # Fallback for other formats
            return np.array(colors)

    @staticmethod
    def _is_single_rgb_triplet(colors) -> bool:
        """Returns True when colors represent one RGB triplet."""
        if isinstance(colors, np.ndarray):
            return colors.ndim == 1 and colors.shape[0] == 3

        if isinstance(colors, list | tuple):
            return len(colors) == 3 and all(np.isscalar(x) for x in colors)

        return False

    def _normalize_point_colors(self, colors, num_points):
        """Normalize point colors and return (values, interpolation token)."""
        if colors is None:
            return None, UsdGeom.Tokens.constant

        if isinstance(colors, wp.array):
            colors = colors.numpy()

        if self._is_single_rgb_triplet(colors):
            colors_arr = np.asarray(colors, dtype=np.float32)
            return colors_arr.reshape(1, 3), UsdGeom.Tokens.constant

        if isinstance(colors, np.ndarray):
            return colors, UsdGeom.Tokens.vertex

        if isinstance(colors, list | tuple):
            # Keep list/tuple inputs as-is for existing valid per-point color inputs.
            if len(colors) == num_points:
                return colors, UsdGeom.Tokens.vertex
            return np.asarray(colors), UsdGeom.Tokens.vertex

        return np.asarray(colors), UsdGeom.Tokens.vertex

    @staticmethod
    def _ensure_scopes_for_path(stage: Usd.Stage, prim_path_str: str):
        """
        Ensure that all parent prims in the hierarchy exist as 'Scope' prims.

        If a prim does not exist at the given path, this method creates all
        non-existent parent prims in its hierarchy as 'Scope' prims. This is
        useful for ensuring a valid hierarchy before defining a prim.

        Parameters:
            stage: The USD stage to operate on.
            prim_path_str: The Sdf.Path string for the target prim.
        """
        # Convert the string to an Sdf.Path object for robust manipulation
        prim_path = Sdf.Path(prim_path_str)

        # First, check if the target prim already exists.
        if stage.GetPrimAtPath(prim_path):
            return

        # We only want to create the parent hierarchy, not the final prim itself.
        parent_path = prim_path.GetParentPath()

        # GetPrefixes() provides a convenient list of all ancestor paths.
        # For "/A/B/C", it returns ["/", "/A", "/A/B"].
        for path in parent_path.GetPrefixes():
            # The absolute root path ('/') always exists, so we can skip it.
            if path == Sdf.Path.absoluteRootPath:
                continue

            # Check if a prim exists at the current ancestor path.
            if not stage.GetPrimAtPath(path):
                stage.DefinePrim(path, "Scope")
