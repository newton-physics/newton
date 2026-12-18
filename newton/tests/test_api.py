# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import inspect
import typing as _t
import unittest


def _get_type_hints(obj):
    """Return evaluated type hints, including extras if available."""
    return _t.get_type_hints(obj, globalns=getattr(obj, "__globals__", None), include_extras=True)


def _param_list(sig: inspect.Signature):
    """Return list of parameters excluding the first one."""
    return list(sig.parameters.values())[1:]


def _is_builder_arg_doc_line(line: str) -> bool:
    """Return True for legacy and type-less Google-style builder arg docs."""
    return line.startswith("builder (ModelBuilder):") or line.startswith("builder:")


def _drop_arg_docs(doc: str, names: tuple[str, ...]) -> str:
    """Remove the Google-style arg entries for ``names``, including continuation lines."""
    kept = []
    skip_indent = None
    for line in doc.splitlines():
        indent = len(line) - len(line.lstrip())
        if skip_indent is not None and line.strip() and indent > skip_indent:
            continue
        skip_indent = None
        if any(line.strip().startswith(f"{name}:") for name in names):
            skip_indent = indent
            continue
        kept.append(line)
    return "\n".join(kept)


def _check_builder_method_matches_importer_function_signature(func, method, method_only: tuple[str, ...] = ()):
    """``method_only`` names builder parameters the importer lacks, such as the importer selection."""
    func_name = func.__name__
    method_name = method.__name__
    sig_func = inspect.signature(func)
    sig_method = inspect.signature(method)

    # Compare parameter lists (excluding the first, which differs: builder vs self)
    func_params = _param_list(sig_func)
    method_params = [p for p in _param_list(sig_method) if p.name not in method_only]

    assert len(func_params) == len(method_params), (
        f"Parameter count mismatch (excluding first): "
        f"{len(func_params)} ({func_name}) != {len(method_params)} ({method_name})"
    )

    # Type hints (evaluated), used to check user-annotated types match
    hints_func = _get_type_hints(func)
    hints_method = _get_type_hints(method)

    # Helper to fetch the *user-annotated* type for a param name; missing => inspect._empty
    def annotated_type(hints_dict, obj, name):
        if name in getattr(obj, "__annotations__", {}):
            # If user provided an annotation, compare the evaluated version
            return hints_dict.get(name, inspect._empty)
        return inspect._empty

    for i, (pf, pm) in enumerate(zip(func_params, method_params, strict=False), start=1):
        # Names must match 1:1 (beyond builder/self)
        assert pf.name == pm.name, f"Param #{i} name mismatch: {pf.name!r} ({func_name}) != {pm.name!r} ({method_name})"
        # Kinds must match (*, /, positional-only, var-positional, keyword-only)
        assert pf.kind == pm.kind, (
            f"Param {pf.name!r} kind mismatch: {pf.kind} ({func_name}) != {pm.kind} ({method_name})"
        )
        # Defaults must match
        assert pf.default == pm.default, (
            f"Param {pf.name!r} default mismatch: {pf.default!r} ({func_name}) != {pm.default!r} ({method_name})"
        )
        # User-annotated type hints must match (if present)
        at_func = annotated_type(hints_func, func, pf.name)
        at_method = annotated_type(hints_method, method, pm.name)
        assert at_func == at_method, (
            f"Param {pf.name!r} annotation mismatch: {at_func!r} ({func_name}) != {at_method!r} ({method_name})"
        )

    # Return type annotations must match (only if user annotated them)
    func_has_ret_annot = "return" in getattr(func, "__annotations__", {})
    method_has_ret_annot = "return" in getattr(method, "__annotations__", {})

    if func_has_ret_annot or method_has_ret_annot:
        ret_func = hints_func.get("return", inspect._empty)
        ret_method = hints_method.get("return", inspect._empty)
        assert ret_func == ret_method, (
            f"Return type annotation mismatch: {ret_func!r} ({func_name}) != {ret_method!r} ({method_name})"
        )

    # Docstrings must match (ignoring surrounding whitespace and indentation)
    lines_doc_func = [line.strip() for line in (func.__doc__ or "").splitlines()]
    # Remove line that contains the docstring for the ModelBuilder argument
    # because this argument does not exist in the method
    doc_func = "\n".join(line for line in lines_doc_func if not _is_builder_arg_doc_line(line)).strip()
    lines_doc_method = [line.strip() for line in _drop_arg_docs(method.__doc__ or "", method_only).splitlines()]
    assert not any(_is_builder_arg_doc_line(line) for line in lines_doc_method), (
        f"Docstring for {method_name} must not document the builder argument"
    )
    doc_method = "\n".join(lines_doc_method).strip()
    assert doc_func == doc_method, f"Docstring mismatch between {func_name} and {method_name}"


class TestApi(unittest.TestCase):
    def test_narrow_phase_keeps_pipeline_controls_private(self):
        """Keep topology specializations and counter ownership out of the public API."""
        from newton.geometry import NarrowPhase  # noqa: PLC0415

        parameters = inspect.signature(NarrowPhase).parameters
        for name in ("_tetrahedron_separation",):
            self.assertNotIn(name, parameters)
        self.assertNotIn("_counters_prepared", inspect.signature(NarrowPhase.launch_custom_write).parameters)

    def test_joint_target_layout_flag_removed(self):
        """Expose coordinate-shaped position targets without a layout switch."""
        import newton  # noqa: PLC0415

        self.assertNotIn("use_coord_layout_targets", newton.__all__)
        self.assertFalse(hasattr(newton, "use_coord_layout_targets"))
        builder = newton.ModelBuilder()
        body = builder.add_link()
        joint = builder.add_joint_free(child=body)
        builder.add_articulation([joint])
        model = builder.finalize(device="cpu")
        self.assertFalse(hasattr(model, "use_coord_layout_targets"))
        self.assertEqual(model.joint_target_q.shape, (7,))
        self.assertEqual(model.control().joint_target_q.shape, (7,))
        self.assertIs(model.joint_target_q_start, model.joint_q_start)

    def test_collision_pipeline_keeps_implicit_tree_private(self):
        """Expose the tree mode without exporting its implementation class."""
        import newton  # noqa: PLC0415

        self.assertFalse(hasattr(newton.geometry, "BroadPhaseImplicitTree"))
        self.assertNotIn("BroadPhaseImplicitTree", newton.geometry.__all__)
        annotation = inspect.signature(newton.CollisionPipeline).parameters["broad_phase"].annotation
        self.assertNotIn("BroadPhaseImplicitTree", str(annotation))

    def test_collision_pipeline_flattens_speculative_contact_config(self):
        """Configure speculative contacts without a single-field wrapper."""
        import newton  # noqa: PLC0415

        parameters = inspect.signature(newton.CollisionPipeline).parameters

        self.assertIn("speculative_contact_gap_max", parameters)
        self.assertNotIn("max_speculative_extension", parameters)
        self.assertNotIn("speculative_config", parameters)
        self.assertFalse(hasattr(newton.CollisionPipeline, "SpeculativeContactConfig"))

    def test_builder_urdf_signature_parity(self):
        from newton import ModelBuilder  # noqa: PLC0415
        from newton._src.utils.import_urdf import parse_urdf  # noqa: PLC0415

        _check_builder_method_matches_importer_function_signature(parse_urdf, ModelBuilder.add_urdf)

    def test_builder_mjcf_signature_parity(self):
        from newton import ModelBuilder  # noqa: PLC0415
        from newton._src.utils.import_mjcf import parse_mjcf  # noqa: PLC0415

        _check_builder_method_matches_importer_function_signature(
            parse_mjcf, ModelBuilder.add_mjcf, method_only=("importer",)
        )

    def test_builder_usd_signature_parity(self):
        from newton import ModelBuilder  # noqa: PLC0415
        from newton._src.utils.import_usd import parse_usd  # noqa: PLC0415

        _check_builder_method_matches_importer_function_signature(parse_usd, ModelBuilder.add_usd)

    def test_tetmesh_create_from_usd_docstring_parity(self):
        from newton import TetMesh  # noqa: PLC0415
        from newton._src.usd.utils import get_tetmesh  # noqa: PLC0415

        doc_func = "\n".join(line.strip() for line in (get_tetmesh.__doc__ or "").splitlines()).strip()
        doc_method = "\n".join(line.strip() for line in (TetMesh.create_from_usd.__doc__ or "").splitlines()).strip()
        assert doc_func == doc_method, "Docstring mismatch between get_tetmesh and TetMesh.create_from_usd"

    def test_get_tetmesh_hides_importer_material_control(self):
        """Keep importer-only material controls out of the public signature."""
        import newton.usd  # noqa: PLC0415

        parameters = inspect.signature(newton.usd.get_tetmesh).parameters

        self.assertNotIn("_load_material", parameters)

    def test_keyword_only_arguments_reject_positional_use(self):
        """Reject positional use of mature keyword-only API options."""
        import warp as wp  # noqa: PLC0415

        import newton  # noqa: PLC0415

        builder = newton.ModelBuilder()
        model = builder.finalize()

        calls = (
            lambda: builder.add_shape_box(-1, wp.transform(), 0.1, 0.2, 0.3),
            lambda: builder.add_body(wp.transform()),
            lambda: newton.ModelBuilder.ShapeConfig(12.0, 34.0),
            lambda: newton.ModelBuilder.JointDofConfig(newton.Axis.Y),
            lambda: newton.solvers.SolverSemiImplicit(model, 0.123),
        )

        for call in calls:
            with self.subTest(call=call), self.assertRaises(TypeError):
                call()

    def test_deprecate_nonkeyword_arguments_rebinds_options(self):
        """Rebind positional options while a deprecation window is active."""
        from newton._src.utils.deprecation import deprecate_nonkeyword_arguments  # noqa: PLC0415

        @deprecate_nonkeyword_arguments
        def func(value, *, option=None):
            return value, option

        with self.assertWarnsRegex(DeprecationWarning, "Passing 'option' positionally"):
            result = func(1, 2)

        self.assertEqual(result, (1, 2))

    def test_deprecate_nonkeyword_arguments_rejects_duplicate_keyword(self):
        """Reject options supplied both positionally and by keyword."""
        from newton._src.utils.deprecation import deprecate_nonkeyword_arguments  # noqa: PLC0415

        @deprecate_nonkeyword_arguments
        def func(value, *, option=None):
            return value, option

        with self.assertRaisesRegex(TypeError, "multiple values for argument 'option'"):
            func(1, 2, option=3)

    def test_keyword_only_api_signatures(self):
        """Expose mature optional API arguments as keyword-only."""
        import newton  # noqa: PLC0415

        body_sig = inspect.signature(newton.ModelBuilder.add_body)
        link_sig = inspect.signature(newton.ModelBuilder.add_link)
        solver_sig = inspect.signature(newton.solvers.SolverSemiImplicit.__init__)

        self.assertEqual(body_sig.parameters["xform"].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertEqual(link_sig.parameters["xform"].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertEqual(solver_sig.parameters["angular_damping"].kind, inspect.Parameter.KEYWORD_ONLY)

    def test_particle_element_options_are_keyword_only(self):
        """Rebind positional particle and element options with a deprecation warning."""
        import warp as wp  # noqa: PLC0415

        import newton  # noqa: PLC0415

        for method_name, first_option in (
            ("add_particle", "radius"),
            ("add_particles", "radius"),
            ("add_spring", "custom_attributes"),
            ("add_tetrahedron", "k_mu"),
        ):
            with self.subTest(method=method_name):
                parameter = inspect.signature(getattr(newton.ModelBuilder, method_name)).parameters[first_option]
                self.assertEqual(parameter.kind, inspect.Parameter.KEYWORD_ONLY)

        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(newton.NewtonDeprecationWarning, "Passing 'radius' positionally"):
            builder.add_particle(wp.vec3(0.0), wp.vec3(0.0), 1.0, 0.25)
        with self.assertWarnsRegex(newton.NewtonDeprecationWarning, "Passing 'radius', 'flags' positionally"):
            corners = [wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 1.0, 0.0), wp.vec3(0.0, 0.0, 1.0)]
            builder.add_particles(corners, [wp.vec3(0.0)] * 3, [1.0] * 3, [0.5] * 3, [0] * 3)
        with self.assertWarnsRegex(newton.NewtonDeprecationWarning, "Passing 'k_mu', 'k_lambda' positionally"):
            builder.add_tetrahedron(0, 1, 2, 3, 10.0, 20.0)
        self.assertEqual(builder.particle_radius, [0.25, 0.5, 0.5, 0.5])
        self.assertEqual(builder.particle_flags[1:], [0, 0, 0])
        self.assertEqual(builder.tet_materials[0][:2], (10.0, 20.0))

    def test_shape_opacity_follows_color(self):
        """Keep shape display arguments adjacent and keyword-only."""
        import newton  # noqa: PLC0415

        method_names = (
            "add_shape",
            "add_shape_plane",
            "add_ground_plane",
            "add_shape_sphere",
            "add_shape_ellipsoid",
            "add_shape_box",
            "add_shape_capsule",
            "add_shape_cylinder",
            "add_shape_cone",
            "add_shape_mesh",
            "add_shape_convex_hull",
            "add_shape_heightfield",
            "add_shape_gaussian",
        )

        for method_name in method_names:
            with self.subTest(method=method_name):
                parameters = list(inspect.signature(getattr(newton.ModelBuilder, method_name)).parameters.values())
                color_index = next(i for i, parameter in enumerate(parameters) if parameter.name == "color")
                opacity = parameters[color_index + 1]
                self.assertEqual(opacity.name, "opacity")
                self.assertEqual(opacity.kind, inspect.Parameter.KEYWORD_ONLY)

    def test_viewer_workspace_icons_exist_in_atlas(self):
        """Ensure every icon referenced by ViewerWorkspace exists in the viewer atlas."""
        import newton  # noqa: PLC0415
        from newton._src.viewer.gui.icons import ICON_NAMES  # noqa: PLC0415
        from newton._src.viewer.gui.workspace import ViewerWorkspace  # noqa: PLC0415

        valid_icons = set(ICON_NAMES)
        for geo_id, icon in ViewerWorkspace.SHAPE_ICONS.items():
            with self.subTest(geo_id=geo_id, icon=icon):
                self.assertIn(icon, valid_icons, f"SHAPE_ICONS[{geo_id!r}] maps to unknown icon {icon!r}")
        for joint in newton.JointType:
            with self.subTest(joint=joint.name):
                icon = ViewerWorkspace.joint_icon(joint)
                self.assertIn(icon, valid_icons, f"JointType.{joint.name} maps to unknown icon {icon!r}")

    def test_viewer_attribute_summary_covers_all_core_specs(self):
        """Ensure attribute_summary formats every core Model AttributeSpec including notify_flags cleanly."""
        import newton  # noqa: PLC0415
        from newton._src.viewer.viewer_attributes import Assignment, attribute_summary  # noqa: PLC0415

        for name, spec in newton.Model._CORE_ATTRIBUTE_SPECS.items():
            summary = attribute_summary(name, spec, None, Assignment.MODEL)
            self.assertIn(f"Model.{name}", summary)
            if spec.notify_flags is not None:
                self.assertIn("Notify flags:", summary)


if __name__ == "__main__":
    unittest.main(verbosity=2)
